"""Deterministic mocked unit tests for GeminiClient (zero live API calls)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from google.genai import errors

from src.config import GeminiConfig, update_env_setting
from src.llm_client import GeminiClient


class _FakeModelsAPI:
    """Stub for `google.genai.Client.models`."""

    def __init__(self, responses: list[object], listed_models: list[object] | None = None) -> None:
        self._responses = list(responses)
        self._listed_models = listed_models or []
        self.generate_calls: list[dict[str, object]] = []
        self.list_calls = 0

    def list(self) -> list[object]:
        self.list_calls += 1
        return list(self._listed_models)

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.generate_calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._responses.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class _FakeSDKClient:
    """Stub for `google.genai.Client`."""

    def __init__(self, responses: list[object], listed_models: list[object] | None = None) -> None:
        self.models = _FakeModelsAPI(responses, listed_models=listed_models)


def _ok_response(text: str, finish_reason: str = "STOP") -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        prompt_feedback=None,
        candidates=[
            SimpleNamespace(
                finish_reason=finish_reason,
                content=SimpleNamespace(parts=[SimpleNamespace(text=text)]),
            )
        ],
    )


def test_missing_credentials_returns_not_configured_without_calls() -> None:
    """Unconfigured client must return not_configured without touching SDK."""
    cfg = GeminiConfig(api_key="", model="gemini-2.5-flash")
    client = GeminiClient(config=cfg)

    assert not client.is_available
    result = client.generate("Xin chào")
    assert not result.ok
    assert result.status == "not_configured"
    assert result.attempts == 0
    assert "Chưa cấu hình" in (result.user_message or "")


def test_successful_mocked_generation_and_credential_redaction() -> None:
    """Successful generation extracts text, latency, and redacts API keys everywhere."""
    fake_secret = "fake-secret-token-for-test-only"
    cfg = GeminiConfig(api_key=fake_secret, model="gemini-2.5-flash", max_retries=1)
    sdk = _FakeSDKClient([_ok_response("Sinh viên được mượn tối đa 5 cuốn [S1].")])
    client = GeminiClient(config=cfg, sdk_client=sdk, sleep_fn=lambda _: None)

    assert fake_secret not in repr(client)
    assert "***" in repr(client)
    assert client._redact_secret(f"Error using {fake_secret}") == "Error using ***"

    result = client.generate("Câu hỏi thử nghiệm", system_instruction="System")
    assert result.ok
    assert result.status == "success"
    assert result.attempts == 1
    assert result.model == "gemini-2.5-flash"
    assert "[S1]" in result.text
    assert len(sdk.models.generate_calls) == 1


def test_invalid_credentials_does_not_retry() -> None:
    """401/403 API key errors must stop immediately without retrying."""
    err = errors.APIError(
        401,
        {"error": {"message": "API key not valid", "status": "UNAUTHENTICATED"}},
    )
    sdk = _FakeSDKClient([err, _ok_response("Should not reach")])
    cfg = GeminiConfig(api_key="invalid", model="gemini-2.5-flash", max_retries=2)
    client = GeminiClient(config=cfg, sdk_client=sdk, sleep_fn=lambda _: None)

    result = client.generate("Test")
    assert result.status == "invalid_api_key"
    assert result.attempts == 1
    assert len(sdk.models.generate_calls) == 1
    assert "không hợp lệ" in (result.user_message or "").lower()


def test_unavailable_model_does_not_retry() -> None:
    """404 model unavailable error must not retry."""
    err = errors.APIError(
        404,
        {"error": {"message": "Model not found", "status": "NOT_FOUND"}},
    )
    sdk = _FakeSDKClient([err])
    cfg = GeminiConfig(api_key="key", model="gemini-nonexistent", max_retries=2)
    client = GeminiClient(config=cfg, sdk_client=sdk, sleep_fn=lambda _: None)

    result = client.generate("Test")
    assert result.status == "model_unavailable"
    assert result.attempts == 1


def test_rate_limit_retries_then_succeeds_and_quota_does_not_retry() -> None:
    """Transient 429 retries within limit, while quota exhaustion fails immediately."""
    transient_429 = errors.APIError(
        429,
        {"error": {"message": "Too many requests, try again shortly", "status": "RESOURCE_EXHAUSTED"}},
    )
    sdk = _FakeSDKClient([transient_429, _ok_response("Thành công sau khi thử lại [S1].")])
    cfg = GeminiConfig(api_key="key", model="gemini-2.5-flash", max_retries=1)
    sleeps: list[float] = []
    client = GeminiClient(config=cfg, sdk_client=sdk, sleep_fn=sleeps.append)

    res = client.generate("Test")
    assert res.ok
    assert res.attempts == 2
    assert len(sleeps) == 1

    quota_err = errors.APIError(
        429,
        {"error": {"message": "You exceeded your current quota", "status": "RESOURCE_EXHAUSTED"}},
    )
    sdk_quota = _FakeSDKClient([quota_err, _ok_response("Unreachable")])
    client_quota = GeminiClient(
        config=GeminiConfig(api_key="key", model="gemini-2.5-flash", max_retries=2),
        sdk_client=sdk_quota,
        sleep_fn=lambda _: None,
    )
    res_quota = client_quota.generate("Test")
    assert res_quota.status == "quota_exceeded"
    assert res_quota.attempts == 1


def test_timeout_enforces_retry_limit() -> None:
    """Timeout errors retry strictly up to `1 + max_retries` attempts."""
    sdk = _FakeSDKClient([TimeoutError("timed out"), TimeoutError("timed out"), TimeoutError("timed out")])
    cfg = GeminiConfig(api_key="key", model="gemini-2.5-flash", max_retries=2)
    client = GeminiClient(config=cfg, sdk_client=sdk, sleep_fn=lambda _: None)

    result = client.generate("Test")
    assert result.status == "timeout"
    assert result.attempts == 3
    assert len(sdk.models.generate_calls) == 3


def test_empty_and_safety_blocked_responses() -> None:
    """Detect empty text responses and safety-blocked finish_reason or prompt_feedback."""
    sdk_empty = _FakeSDKClient([_ok_response("   ")])
    cfg = GeminiConfig(api_key="key", model="gemini-2.5-flash", max_retries=1)
    client_empty = GeminiClient(config=cfg, sdk_client=sdk_empty, sleep_fn=lambda _: None)

    res_empty = client_empty.generate("Test")
    assert res_empty.status == "empty_response"
    assert res_empty.attempts == 1

    sdk_safety = _FakeSDKClient([_ok_response("", finish_reason="SAFETY")])
    client_safety = GeminiClient(config=cfg, sdk_client=sdk_safety, sleep_fn=lambda _: None)
    res_safety = client_safety.generate("Test")
    assert res_safety.status == "safety_blocked"
    assert res_safety.finish_reason == "SAFETY"

    prompt_blocked = SimpleNamespace(
        text="",
        prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
        candidates=[],
    )
    sdk_prompt_block = _FakeSDKClient([prompt_blocked])
    client_prompt_block = GeminiClient(config=cfg, sdk_client=sdk_prompt_block, sleep_fn=lambda _: None)
    res_pblock = client_prompt_block.generate("Test")
    assert res_pblock.status == "safety_blocked"


def test_model_discovery_filters_non_text_models_and_safe_env_update(tmp_path: Path) -> None:
    """Model discovery ignores image/embedding models and update_env_setting rejects secret keys."""
    listed = [
        SimpleNamespace(name="models/gemini-2.5-flash-image", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-nano-banana-3", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=["generateContent"]),
        SimpleNamespace(name="models/gemini-2.5-pro", supported_actions=["generateContent"]),
    ]
    sdk = _FakeSDKClient([], listed_models=listed)
    cfg = GeminiConfig(api_key="key", model="")
    client = GeminiClient(config=cfg, sdk_client=sdk)

    assert client.discover_model() == "gemini-2.5-flash"

    env_file = tmp_path / ".env"
    env_file.write_text("GEMINI_API_KEY=keep_untouched\n", encoding="utf-8")
    update_env_setting("GEMINI_MODEL", "gemini-2.5-flash", env_path=env_file)
    content = env_file.read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=keep_untouched" in content
    assert "GEMINI_MODEL=gemini-2.5-flash" in content

    with pytest.raises(ValueError):
        update_env_setting("GEMINI_API_KEY", "nope", env_path=env_file)

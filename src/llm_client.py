"""Official Google Gen AI (google-genai) client with safe error and retry handling."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Final

from google import genai
from google.genai import errors, types

from src.config import GeminiConfig, load_config, update_env_setting
from src.models import GenerationResult, GenerationStatus

PREFERRED_MODELS: Final[tuple[str, ...]] = (
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
)

_EXCLUDED_MODEL_TOKENS: Final[tuple[str, ...]] = (
    "image",
    "nano-banana",
    "embedding",
    "tts",
    "audio",
    "robotics",
    "computer-use",
    "veo",
    "imagen",
    "lyria",
    "aqa",
)

_BLOCKING_FINISH_REASONS: Final[frozenset[str]] = frozenset(
    {
        "SAFETY",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "RECITATION",
        "MODEL_ARMOR",
    }
)


def _strip_model_prefix(name: str) -> str:
    """Normalize model IDs by removing an optional `models/` prefix."""
    cleaned = name.strip()
    if cleaned.startswith("models/"):
        return cleaned[len("models/") :]
    return cleaned


def _normalize_enum_name(value: Any) -> str | None:
    """Convert an SDK enum or string to an uppercase identifier."""
    if value is None:
        return None
    name = getattr(value, "name", None)
    if isinstance(name, str) and name:
        return name.upper()
    text = str(value).strip()
    if not text:
        return None
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    return text.upper()


class GeminiClient:
    """Wrapper around `google.genai.Client` with model discovery, bounded retries, and Vietnamese errors."""

    def __init__(
        self,
        config: GeminiConfig | None = None,
        *,
        sdk_client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config if config is not None else load_config().gemini
        self._sdk_client = sdk_client
        self._sleep_fn = sleep_fn
        self._resolved_model: str | None = (
            _strip_model_prefix(self.config.model) if self.config.model.strip() else None
        )

    def __repr__(self) -> str:
        return f"GeminiClient(config={self.config!r}, resolved_model={self._resolved_model!r})"

    @property
    def is_available(self) -> bool:
        """Return True when a configured API key or injected test SDK client exists."""
        return self._sdk_client is not None or self.config.is_configured

    @property
    def current_model(self) -> str:
        """Return the active resolved/configured model name or empty string."""
        if self._resolved_model:
            return self._resolved_model
        return _strip_model_prefix(self.config.model) if self.config.model.strip() else ""

    def _get_sdk_client(self) -> Any:
        """Lazily construct and reuse the underlying google.genai.Client instance."""
        if self._sdk_client is None:
            timeout_ms = max(5000, int(self.config.timeout_seconds) * 1000)
            self._sdk_client = genai.Client(
                api_key=self.config.api_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )
        return self._sdk_client

    def _redact_secret(self, message: str) -> str:
        """Ensure the configured API key never appears in returned messages."""
        if self.config.api_key and self.config.api_key in message:
            return message.replace(self.config.api_key, "***")
        return message

    @staticmethod
    def _is_text_generation_gemini(model_obj: Any) -> str | None:
        """Return normalized model ID if the listed model supports text generation."""
        raw_name = getattr(model_obj, "name", "")
        if not isinstance(raw_name, str) or not raw_name.strip():
            return None
        short_name = _strip_model_prefix(raw_name)
        lowered = short_name.lower()
        if "gemini" not in lowered:
            return None
        if any(token in lowered for token in _EXCLUDED_MODEL_TOKENS):
            return None

        actions = getattr(model_obj, "supported_actions", None)
        if actions:
            normalized_actions = {str(a) for a in actions}
            if "generateContent" not in normalized_actions:
                return None
        return short_name

    def discover_model(self) -> str | None:
        """Query available models and choose a fast, compatible Gemini text model."""
        if not self.is_available:
            return None

        client = self._get_sdk_client()
        available: list[str] = []
        for model_obj in client.models.list():
            candidate = self._is_text_generation_gemini(model_obj)
            if candidate:
                available.append(candidate)

        if not available:
            return None

        available_set = set(available)
        for preferred in PREFERRED_MODELS:
            if preferred in available_set:
                self._resolved_model = preferred
                return preferred

        self._resolved_model = available[0]
        return available[0]

    def resolve_model(
        self,
        *,
        persist_to_env: bool = False,
        env_path: Path | None = None,
    ) -> str:
        """Return the configured model or discover an available Gemini text model."""
        if self._resolved_model:
            return self._resolved_model

        discovered = self.discover_model()
        if not discovered:
            raise RuntimeError("Không tìm thấy mô hình Gemini nào hỗ trợ sinh văn bản.")

        if persist_to_env:
            update_env_setting("GEMINI_MODEL", discovered, env_path=env_path)
        return discovered

    def _classify_exception(self, exc: Exception) -> tuple[GenerationStatus, bool, str]:
        """Map SDK/network exceptions to structured status, retryability, and Vietnamese message."""
        if isinstance(exc, TimeoutError):
            return (
                "timeout",
                True,
                "Yêu cầu tới Gemini đã quá thời gian chờ. Hệ thống đang hiển thị các đoạn văn bản liên quan đã truy xuất.",
            )
        if isinstance(exc, ConnectionError):
            return (
                "network_error",
                True,
                "Không thể kết nối tới dịch vụ Gemini do sự cố mạng. Hệ thống đang hiển thị các đoạn văn bản liên quan.",
            )

        code = getattr(exc, "code", None)
        status_str = str(getattr(exc, "status", "") or "").upper()
        msg_lower = self._redact_secret(str(exc)).lower()

        if (
            code in (401, 403)
            or "UNAUTHENTICATED" in status_str
            or "PERMISSION_DENIED" in status_str
            or "api_key_invalid" in msg_lower
            or "api key not valid" in msg_lower
            or "invalid api key" in msg_lower
        ):
            return (
                "invalid_api_key",
                False,
                "Khóa Gemini API không hợp lệ hoặc không có quyền truy cập. Vui lòng kiểm tra lại cấu hình trong tệp .env.",
            )

        if (
            code == 404
            or "NOT_FOUND" in status_str
            or ("model" in msg_lower and "not found" in msg_lower)
            or "not supported for generatecontent" in msg_lower
        ):
            return (
                "model_unavailable",
                False,
                "Mô hình Gemini được cấu hình hiện không khả dụng. Vui lòng kiểm tra lại GEMINI_MODEL.",
            )

        is_429 = code == 429 or "RESOURCE_EXHAUSTED" in status_str or "too many requests" in msg_lower
        if is_429:
            if any(
                kw in msg_lower
                for kw in ("quota", "billing", "limit: 0", "exceeded your current quota")
            ):
                return (
                    "quota_exceeded",
                    False,
                    "Hạn mức (quota) của Gemini API đã hết. Hệ thống chuyển sang chế độ chỉ truy xuất tài liệu.",
                )
            return (
                "rate_limited",
                True,
                "Gemini API đang giới hạn tần suất yêu cầu. Vui lòng thử lại sau ít phút.",
            )

        if (
            code in (408, 504)
            or "DEADLINE_EXCEEDED" in status_str
            or "timed out" in msg_lower
            or "timeout" in msg_lower
        ):
            return (
                "timeout",
                True,
                "Yêu cầu tới Gemini đã hết thời gian chờ. Hệ thống đang hiển thị các đoạn văn bản liên quan.",
            )

        if (
            code == 503
            or "UNAVAILABLE" in status_str
            or "connection" in msg_lower
            or "network" in msg_lower
        ):
            return (
                "network_error",
                True,
                "Dịch vụ Gemini tạm thời gián đoạn hoặc gặp lỗi mạng. Hệ thống đang hiển thị tài liệu đã truy xuất.",
            )

        retryable = isinstance(exc, errors.APIError) and code == 500
        return (
            "api_error",
            retryable,
            "Đã xảy ra lỗi khi gọi Gemini API. Hệ thống đang hiển thị các đoạn văn bản liên quan đã truy xuất.",
        )

    @staticmethod
    def _extract_response_content(response: Any) -> tuple[str, str | None, bool]:
        """Extract generated text, finish reason, and whether safety/block triggered."""
        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = _normalize_enum_name(getattr(prompt_feedback, "block_reason", None))
        if block_reason and block_reason != "BLOCK_REASON_UNSPECIFIED":
            return "", block_reason, True

        candidates = getattr(response, "candidates", None) or []
        finish_reason: str | None = None
        if candidates:
            finish_reason = _normalize_enum_name(getattr(candidates[0], "finish_reason", None))
            if finish_reason in _BLOCKING_FINISH_REASONS:
                return "", finish_reason, True

        text = ""
        try:
            raw_text = getattr(response, "text", None)
            if isinstance(raw_text, str):
                text = raw_text
        except Exception:
            text = ""

        if not text and candidates:
            content = getattr(candidates[0], "content", None)
            parts = getattr(content, "parts", None) or []
            collected = [
                part.text
                for part in parts
                if isinstance(getattr(part, "text", None), str)
            ]
            text = "".join(collected)

        return text.strip(), finish_reason, False

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: str | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        max_retries: int | None = None,
    ) -> GenerationResult:
        """Generate grounded text via Gemini with bounded retries and latency measurement."""
        start_time = time.perf_counter()

        if not self.is_available:
            return GenerationResult(
                text="",
                model="",
                status="not_configured",
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                attempts=0,
                user_message="Chưa cấu hình khóa Gemini API. Hệ thống đang hoạt động ở chế độ chỉ truy xuất tài liệu.",
            )

        try:
            model_id = self.resolve_model(persist_to_env=False)
        except Exception as exc:
            status, _, msg = self._classify_exception(exc)
            if isinstance(exc, RuntimeError) and "Không tìm thấy mô hình" in str(exc):
                status = "model_unavailable"
                msg = str(exc)
            return GenerationResult(
                text="",
                model=self.current_model,
                status=status,
                latency_ms=(time.perf_counter() - start_time) * 1000.0,
                attempts=0,
                user_message=msg,
            )

        effective_max_tokens = (
            self.config.max_output_tokens
            if max_output_tokens is None
            else int(max_output_tokens)
        )
        effective_temp = (
            self.config.temperature if temperature is None else float(temperature)
        )
        effective_retries = (
            self.config.max_retries if max_retries is None else max(0, int(max_retries))
        )

        gen_config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            max_output_tokens=effective_max_tokens,
            temperature=effective_temp,
        )

        client = self._get_sdk_client()
        max_attempts = 1 + effective_retries
        last_status: GenerationStatus = "api_error"
        last_message = "Không thể nhận phản hồi từ Gemini API."

        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=gen_config,
                )
                text, finish_reason, blocked = self._extract_response_content(response)
                elapsed_ms = (time.perf_counter() - start_time) * 1000.0

                if blocked:
                    return GenerationResult(
                        text="",
                        model=model_id,
                        status="safety_blocked",
                        latency_ms=elapsed_ms,
                        attempts=attempt,
                        finish_reason=finish_reason,
                        user_message="Phản hồi của Gemini bị chặn bởi bộ lọc an toàn. Hệ thống đang hiển thị tài liệu truy xuất được.",
                    )

                if not text:
                    return GenerationResult(
                        text="",
                        model=model_id,
                        status="empty_response",
                        latency_ms=elapsed_ms,
                        attempts=attempt,
                        finish_reason=finish_reason,
                        user_message="Gemini trả về phản hồi rỗng. Vui lòng kiểm tra các đoạn tài liệu đã truy xuất.",
                    )

                return GenerationResult(
                    text=text,
                    model=model_id,
                    status="success",
                    latency_ms=elapsed_ms,
                    attempts=attempt,
                    finish_reason=finish_reason,
                )
            except Exception as exc:
                last_status, retryable, last_message = self._classify_exception(exc)
                if not retryable or attempt >= max_attempts:
                    return GenerationResult(
                        text="",
                        model=model_id,
                        status=last_status,
                        latency_ms=(time.perf_counter() - start_time) * 1000.0,
                        attempts=attempt,
                        user_message=last_message,
                    )
                self._sleep_fn(min(2.0, 0.5 * attempt))

        return GenerationResult(
            text="",
            model=model_id,
            status=last_status,
            latency_ms=(time.perf_counter() - start_time) * 1000.0,
            attempts=max_attempts,
            user_message=last_message,
        )

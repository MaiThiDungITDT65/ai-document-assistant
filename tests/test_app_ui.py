"""Automated UI and session-state tests using Streamlit AppTest (zero live Gemini calls)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from src.config import PROJECT_ROOT, GeminiConfig
from src.llm_client import GeminiClient

APP_FILE = str(PROJECT_ROOT / "app.py")


class _FakeModels:
    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, object]] = []

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self._handler(contents, len(self.calls))
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            text=outcome,
            prompt_feedback=None,
            candidates=[
                SimpleNamespace(
                    finish_reason="STOP",
                    content=SimpleNamespace(parts=[SimpleNamespace(text=outcome)]),
                )
            ],
        )


def _mock_client(handler, *, configured: bool = True) -> tuple[GeminiClient, _FakeModels]:
    models = _FakeModels(handler)
    sdk = SimpleNamespace(models=models) if configured else None
    cfg = GeminiConfig(
        api_key="mock-ui-key" if configured else "",
        model="gemini-2.5-flash" if configured else "",
        max_retries=0,
    )
    client = GeminiClient(config=cfg, sdk_client=sdk, sleep_fn=lambda _: None)
    return client, models


def test_startup_empty_library_and_sample_load_index_remove() -> None:
    """Verify startup empty metrics, sample loading, duplicate prevention, indexing, and removal."""
    client, models = _mock_client(lambda *_: "Unused")
    with patch("src.ui.state.create_llm_client", return_value=client):
        at = AppTest.from_file(APP_FILE, default_timeout=30).run()
        assert not at.exception
        assert len(models.calls) == 0

        # Empty library metrics at startup
        assert at.main.metric[0].value == "0"
        assert at.main.metric[1].value == "0"
        assert at.main.metric[2].value == "0"
        assert at.main.metric[3].value == "Chưa lập chỉ mục"

        # Load 6 fictional sample documents
        at.button(key="btn_load_sample").click().run()
        assert not at.exception
        assert at.main.metric[0].value == "6"
        assert at.main.metric[3].value == "Chưa lập chỉ mục"

        # Duplicate sample loading prevented
        at.button(key="btn_load_sample").click().run()
        assert not at.exception
        assert at.main.metric[0].value == "6"
        assert any("trùng lặp" in info.value for info in at.info)

        # Build FAISS index -> 64 chunks, 64 vectors under Config D (120/30)
        at.button(key="btn_build_index").click().run()
        assert not at.exception
        assert at.main.metric[0].value == "6"
        assert at.main.metric[1].value == "64"
        assert at.main.metric[2].value == "64"
        assert at.main.metric[3].value == "Sẵn sàng"

        # Remove one individual document and confirm index remains consistent
        first_doc_id = next(iter(at.session_state["documents"].keys()))
        at.button(key=f"remove_doc_{first_doc_id}").click().run()
        assert not at.exception
        assert at.main.metric[0].value == "5"
        assert at.session_state["vector_store"].ntotal < 64
        assert len(models.calls) == 0


def test_chat_empty_mocked_citations_retrieval_only_and_no_duplicate_rerun() -> None:
    """Test Page 2 empty state, mocked RAG, invalid citations, API fallback, and rerun safety."""
    def _handler(contents: str, call_idx: int) -> str:
        user_q = contents.split("<USER_QUESTION>")[-1].lower()
        if "trích dẫn sai" in user_q:
            return "Theo tài liệu [S9], thông tin không có trong nguồn."
        if "lỗi mạng" in user_q:
            raise ConnectionError("Simulated network outage")
        return "Sinh viên bậc đại học được mượn tối đa 5 cuốn sách trong 14 ngày [S1]."

    client, models = _mock_client(_handler)
    with patch("src.ui.state.create_llm_client", return_value=client):
        at = AppTest.from_file(APP_FILE, default_timeout=30).run()

        # Navigate to AI Chat with empty index -> empty state, 0 API calls
        at.switch_page("app_pages/ai_chat.py").run()
        assert not at.exception
        assert len(models.calls) == 0
        assert any("Kho tri thức" in (inf.title or "") or "Chưa có tài liệu" in inf.value for inf in at.info)

        # Return to library, load sample docs & build index
        at.switch_page("app_pages/document_library.py").run()
        at.button(key="btn_load_sample").click().run()
        at.button(key="btn_build_index").click().run()

        # Navigate to AI Chat and submit mocked Vietnamese question
        at.switch_page("app_pages/ai_chat.py").run()
        assert not at.exception
        at.chat_input(key="ai_chat_input").set_value(
            "Sinh viên bậc đại học được mượn tối đa bao nhiêu cuốn sách?"
        ).run()
        assert not at.exception
        assert len(models.calls) == 1
        assert len(at.session_state["chat_messages"]) == 2
        last_res = at.session_state["chat_messages"][-1]["rag_response"]
        assert last_res.response_mode == "rag_generated"
        assert last_res.citation_status == "valid"

        # Rerun and page navigation must NOT trigger duplicate Gemini calls
        at.run()
        at.switch_page("app_pages/document_library.py").run()
        at.switch_page("app_pages/ai_chat.py").run()
        assert len(models.calls) == 1

        # Toggle to retrieval-only mode -> 0 additional LLM calls
        at.toggle(key="toggle_enable_generation").set_value(False).run()
        at.chat_input(key="ai_chat_input").set_value(
            "Học bổng loại Giỏi yêu cầu GPA bao nhiêu?"
        ).run()
        assert not at.exception
        assert len(models.calls) == 1
        ro_res = at.session_state["chat_messages"][-1]["rag_response"]
        assert ro_res.response_mode == "retrieval_only"
        assert len(ro_res.retrieved_sources) >= 1

        # Re-enable generation: test invalid citation warning
        at.toggle(key="toggle_enable_generation").set_value(True).run()
        at.chat_input(key="ai_chat_input").set_value("Câu hỏi kiểm tra trích dẫn sai").run()
        assert len(models.calls) == 2
        inv_res = at.session_state["chat_messages"][-1]["rag_response"]
        assert inv_res.citation_status == "invalid_citations"
        assert any("không tồn tại" in w.value or "không hợp lệ" in w.value for w in at.warning)

        # Test API failure fallback preserves retrieved sources
        at.chat_input(key="ai_chat_input").set_value("Câu hỏi gặp lỗi mạng").run()
        assert not at.exception
        assert len(models.calls) == 3
        err_res = at.session_state["chat_messages"][-1]["rag_response"]
        assert err_res.response_mode == "retrieval_only"
        assert err_res.generation_status == "network_error"
        assert len(err_res.retrieved_sources) >= 1
        assert len(at.error) >= 1


def test_retrieval_explorer_and_evaluation_pages_and_missing_outputs(tmp_path: Path) -> None:
    """Verify Page 3 semantic explorer, Page 4 dashboard, and missing evaluation output handling."""
    client, models = _mock_client(lambda *_: "Unused", configured=False)
    with patch("src.ui.state.create_llm_client", return_value=client):
        at = AppTest.from_file(APP_FILE, default_timeout=30).run()

        # Load and index sample docs
        at.button(key="btn_load_sample").click().run()
        at.button(key="btn_build_index").click().run()

        # Page 3: Retrieval Explorer works without Gemini API
        at.switch_page("app_pages/retrieval_explorer.py").run()
        assert not at.exception
        at.text_input(key="explorer_query_input").set_value(
            "Học bổng trao đổi quốc tế yêu cầu IELTS bao nhiêu?"
        )
        at.slider(key="explorer_top_k_slider").set_value(3)
        at.slider(key="explorer_threshold_slider").set_value(0.25)
        at.form("semantic_search_form").form_submit_button[0].click().run()
        assert not at.exception
        resp = at.session_state["explorer_last_response"]
        assert resp is not None
        assert len(resp.results) >= 1
        assert len(at.get("plotly_chart")) == 1
        assert len(models.calls) == 0

        # Page 4: Evaluation dashboard renders real outputs
        at.switch_page("app_pages/system_evaluation.py").run()
        assert not at.exception
        assert len(at.get("plotly_chart")) >= 4
        assert any("0.00%" in w.value for w in at.warning)

        # Missing evaluation outputs handled gracefully
        at.session_state["outputs_dir"] = tmp_path / "missing_outputs"
        at.run()
        assert not at.exception
        assert any("Thiếu" in (e.title or "") or "evaluate.py" in e.value for e in at.error)


def test_session_state_isolation_between_independent_sessions() -> None:
    """Two independent AppTest sessions must not share documents, indexes, or chat state."""
    client_a, _ = _mock_client(lambda *_: "Unused")
    client_b, _ = _mock_client(lambda *_: "Unused")

    with patch("src.ui.state.create_llm_client", return_value=client_a):
        at_a = AppTest.from_file(APP_FILE, default_timeout=30).run()
        at_a.button(key="btn_load_sample").click().run()
        at_a.button(key="btn_build_index").click().run()
        assert at_a.main.metric[0].value == "6"

    with patch("src.ui.state.create_llm_client", return_value=client_b):
        at_b = AppTest.from_file(APP_FILE, default_timeout=30).run()
        assert at_b.main.metric[0].value == "0"
        assert at_b.session_state["vector_store"].ntotal == 0


def test_upload_validation_last_doc_removal_stale_history_and_clear_actions() -> None:
    """Verify upload validation, stale-chat warning, last-doc removal, failed rebuild rollback, and clears."""
    client, models = _mock_client(
        lambda *_: "Sinh viên được mượn tối đa 5 cuốn sách [S1]."
    )
    with patch("src.ui.state.create_llm_client", return_value=client):
        at = AppTest.from_file(APP_FILE, default_timeout=30).run()

        # Upload valid TXT, empty TXT, and corrupted PDF (extension filter is enforced by st.file_uploader)
        valid_txt = "Sinh viên được mượn tối đa 5 cuốn sách giáo trình tại thư viện.".encode("utf-8")
        uploader = at.file_uploader(key="doc_uploader")
        uploader.upload("valid_rules.txt", valid_txt)
        uploader.upload("empty.txt", b"")
        uploader.upload("broken.pdf", b"%PDF-broken")
        at.run()
        assert not at.exception
        assert at.main.metric[0].value == "1"
        assert len(at.error) >= 2  # Empty & corrupted errors surfaced in Vietnamese

        # Build index -> 1 doc, 1 vector
        at.button(key="btn_build_index").click().run()
        assert at.main.metric[2].value == "1"
        assert at.main.metric[3].value == "Sẵn sàng"

        # Simulate failed rebuild -> prior valid index state must remain intact
        with patch.object(
            at.session_state["vector_store"],
            "rebuild",
            side_effect=RuntimeError("Simulated rebuild failure"),
        ):
            at.button(key="btn_build_index").click().run()
        assert not at.exception
        assert at.session_state["vector_store"].ntotal == 1
        assert len(at.error) >= 1

        # Ask a question referencing valid_rules.txt
        at.switch_page("app_pages/ai_chat.py").run()
        at.chat_input(key="ai_chat_input").set_value(
            "Sinh viên được mượn tối đa bao nhiêu cuốn sách?"
        ).run()
        assert len(models.calls) == 1

        # Remove the last document -> resets library & marks stale history on AI Chat
        at.switch_page("app_pages/document_library.py").run()
        last_doc_id = next(iter(at.session_state["documents"].keys()))
        at.button(key=f"remove_doc_{last_doc_id}").click().run()
        assert not at.exception
        assert at.main.metric[0].value == "0"
        assert at.main.metric[1].value == "0"
        assert at.main.metric[2].value == "0"
        assert at.main.metric[3].value == "Chưa lập chỉ mục"

        # Re-load sample, index, then test clear chat and two-step clear library
        at.button(key="btn_load_sample").click().run()
        at.button(key="btn_build_index").click().run()
        assert at.main.metric[0].value == "6"

        at.switch_page("app_pages/ai_chat.py").run()
        assert any("đã bị xóa khỏi thư viện" in w.value for w in at.warning)
        at.button(key="btn_clear_chat").click().run()
        assert at.session_state["chat_messages"] == []

        at.switch_page("app_pages/document_library.py").run()
        at.button(key="btn_clear_library").click().run()
        at.button(key="btn_confirm_clear_library").click().run()
        assert not at.exception
        assert at.main.metric[0].value == "0"
        assert at.session_state["vector_store"].ntotal == 0


def test_evaluation_dashboard_corrupted_json_and_metric_consistency(tmp_path: Path) -> None:
    """Verify Page 4 metrics match evaluation_summary.json and handle corrupted JSON safely."""
    client, _ = _mock_client(lambda *_: "Unused", configured=False)
    summary = json.loads(Path("outputs/evaluation_summary.json").read_text(encoding="utf-8"))
    held_sem = summary["held_out_results"]["semantic_faiss"]

    with patch("src.ui.state.create_llm_client", return_value=client):
        at = AppTest.from_file(APP_FILE, default_timeout=30).run()
        at.switch_page("app_pages/system_evaluation.py").run()
        assert not at.exception

        metric_values = [m.value for m in at.main.metric]
        assert f"{held_sem['recall_at_5']:.2%}" in metric_values
        assert f"{held_sem['mrr']:.4f}" in metric_values

        # Corrupted outputs directory -> graceful Vietnamese error
        bad_dir = tmp_path / "corrupted_outputs"
        bad_dir.mkdir(parents=True, exist_ok=True)
        for fname in (
            "evaluation_summary.json",
            "selected_config.json",
            "evaluation_results.csv",
            "configuration_comparison.csv",
            "category_metrics.csv",
            "threshold_analysis.csv",
        ):
            (bad_dir / fname).write_text("{invalid-json-or-csv", encoding="utf-8")

        at.session_state["outputs_dir"] = bad_dir
        at.run()
        assert not at.exception
        assert any("Không thể đọc" in e.value or "Thiếu" in (e.title or "") for e in at.error)

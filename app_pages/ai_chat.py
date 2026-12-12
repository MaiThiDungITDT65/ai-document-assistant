"""Page 2: Grounded AI Question-Answering chat interface with source citations."""

from __future__ import annotations

import uuid
from typing import Any

import streamlit as st

from src.models import Document, RAGResponse
from src.rag_pipeline import RAGPipeline
from src.ui.components import render_source_evidence_cards
from src.ui.state import build_or_rebuild_index, clear_chat_history

SAMPLE_CHAT_SUGGESTIONS: dict[str, str] = {
    ":material/menu_book: Hạn mức mượn sách thư viện": (
        "Sinh viên bậc đại học được mượn tối đa bao nhiêu cuốn sách và trong bao nhiêu ngày?"
    ),
    ":material/school: Điều kiện học bổng loại Giỏi": (
        "Học bổng Khuyến khích học tập loại Giỏi yêu cầu GPA và điểm rèn luyện tối thiểu bao nhiêu?"
    ),
    ":material/psychology: Số tín chỉ tốt nghiệp ngành AI": (
        "Để tốt nghiệp ngành Trí tuệ nhân tạo ở MTTU, sinh viên cần tích lũy tối thiểu bao nhiêu tín chỉ?"
    ),
    ":material/language: Yêu cầu tiếng Anh trao đổi quốc tế": (
        "International exchange programs taught in English require what minimum IELTS or TOEFL score?"
    ),
    ":material/event_note: Rút học phần tuần thứ 3": (
        "Sinh viên rút học phần vào tuần thứ 3 của học kỳ có được hoàn học phí không và ghi điểm gì?"
    ),
}


def _render_response_metadata(res: RAGResponse, active_doc_ids: set[str], msg_id: str) -> None:
    """Display response mode badge, citation status, latency breakdown, and evidence cards."""
    if res.response_mode == "rag_generated":
        st.caption(
            f":green[**Trả lời AI có trích dẫn**] · Mô hình: `{res.model}` · "
            f"Truy xuất: {res.retrieval_latency_ms:.1f} ms · "
            f"Sinh văn bản: {res.generation_latency_ms:.1f} ms · "
            f"Tổng thời gian phản hồi: {res.total_latency_ms:.1f} ms"
        )
    elif res.response_mode == "insufficient_evidence":
        st.warning(
            "Thiếu bằng chứng đủ mạnh để khẳng định câu trả lời từ tài liệu hiện có.",
            icon=":material/help:",
        )
        if res.model:
            st.caption(
                f"Mô hình: `{res.model}` · Truy xuất: {res.retrieval_latency_ms:.1f} ms · "
                f"Sinh văn bản: {res.generation_latency_ms:.1f} ms"
            )
    else:
        if res.generation_status in ("disabled", "not_configured"):
            st.info(
                "Chế độ chỉ truy xuất: đang hiển thị các đoạn văn bản liên quan (không gọi Gemini).",
                icon=":material/search:",
            )
        else:
            st.error(
                res.user_message
                or "Gemini API gặp sự cố. Hệ thống đang giữ nguyên các đoạn tài liệu đã truy xuất.",
                title="Không thể gọi Gemini — đã chuyển sang chế độ chỉ truy xuất",
                icon=":material/cloud_off:",
            )
        st.caption(f"Thời gian truy xuất: {res.retrieval_latency_ms:.1f} ms")

    if res.citation_status in ("invalid_citations", "mixed_citations", "malformed_citations", "missing_citations"):
        if res.user_message:
            st.warning(res.user_message, icon=":material/warning:")
    elif res.citation_status == "valid":
        cited_labels = ", ".join(s.label for s in res.cited_sources)
        st.caption(f"Trạng thái trích dẫn: **Hợp lệ** ({cited_labels})")

    render_source_evidence_cards(
        res.retrieved_sources,
        res.cited_sources,
        active_doc_ids,
        msg_id=msg_id,
    )


def _sync_generation_toggle() -> None:
    val = bool(st.session_state.get("toggle_enable_generation", False))
    st.session_state.enable_generation = val
    st.session_state.rag_pipeline.enable_generation = val


st.title("Hỏi đáp tài liệu với AI")
st.caption(
    "Đặt câu hỏi dựa trên tài liệu đã tải lên và nhận câu trả lời kèm nguồn tham chiếu."
)

docs: dict[str, Document] = st.session_state.documents
store = st.session_state.vector_store
pipeline: RAGPipeline = st.session_state.rag_pipeline
llm_client = st.session_state.llm_client
active_doc_ids = set(docs.keys())

# Top controls
with st.container(horizontal=True, vertical_alignment="center"):
    st.toggle(
        "Bật sinh câu trả lời với Gemini",
        value=bool(st.session_state.enable_generation),
        disabled=(not llm_client.is_available),
        key="toggle_enable_generation",
        on_change=_sync_generation_toggle,
        help="Khi tắt hoặc chưa có khóa API, hệ thống hoạt động ở chế độ chỉ truy xuất tài liệu.",
    )
    if st.button(
        "Xóa hội thoại",
        icon=":material/delete_sweep:",
        disabled=(len(st.session_state.chat_messages) == 0),
        key="btn_clear_chat",
    ):
        clear_chat_history()
        st.rerun()

if not llm_client.is_available or not st.session_state.enable_generation:
    st.info(
        "**Chế độ chỉ truy xuất**: Hệ thống sẽ tìm kiếm và hiển thị các đoạn văn bản liên quan nhất "
        "kèm độ tương đồng cosine mà không gửi yêu cầu tới Gemini.",
        icon=":material/manage_search:",
    )

# Empty index state
if store.ntotal == 0:
    with st.container(border=True):
        if docs:
            st.warning(
                "Bạn đã nạp tài liệu nhưng chưa lập chỉ mục vector FAISS. "
                "Vui lòng lập chỉ mục trước khi đặt câu hỏi.",
                icon=":material/sync_problem:",
            )
            with st.container(horizontal=True):
                if st.button(
                    "Lập chỉ mục ngay",
                    type="primary",
                    icon=":material/bolt:",
                    key="btn_chat_build_index",
                ):
                    ok, msg = build_or_rebuild_index()
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
                if st.button("Mở Thư viện tài liệu", key="btn_chat_open_lib"):
                    st.switch_page("app_pages/document_library.py")
        else:
            st.info(
                "Chưa có tài liệu nào được lập chỉ mục. Hãy tải tài liệu lên hoặc nạp bộ tài liệu mẫu "
                "tại trang **Thư viện tài liệu** trước khi bắt đầu hỏi đáp.",
                title="Kho tri thức đang trống",
                icon=":material/library_books:",
            )
            if st.button(
                "Đi tới Thư viện tài liệu",
                type="primary",
                icon=":material/arrow_forward:",
                key="btn_goto_library",
            ):
                st.switch_page("app_pages/document_library.py")
    st.stop()

if st.session_state.index_dirty:
    st.warning(
        "Thư viện tài liệu đã thay đổi sau lần lập chỉ mục gần nhất. "
        "Kết quả truy xuất hiện phản ánh chỉ mục cũ cho đến khi bạn cập nhật chỉ mục.",
        icon=":material/warning:",
    )
    if st.button("Cập nhật chỉ mục ngay", key="btn_chat_refresh_index"):
        ok, msg = build_or_rebuild_index()
        if ok:
            st.success(msg)
            st.rerun()
        else:
            st.error(msg)

# Render chat history
for msg in st.session_state.chat_messages:
    role = msg["role"]
    with st.chat_message(role):
        if role == "user":
            st.markdown(f"**Câu hỏi của bạn:** {msg['content']}")
        else:
            rag_res: RAGResponse | None = msg.get("rag_response")
            if rag_res is not None and rag_res.generation_status == "disabled":
                st.markdown(
                    "Chế độ chỉ truy xuất (đã tắt Gemini): Hệ thống đang hiển thị các đoạn văn bản liên quan đến câu hỏi."
                )
            else:
                st.markdown(msg["content"])
            if rag_res is not None:
                _render_response_metadata(rag_res, active_doc_ids, msg["id"])

# Chat input & empty-chat suggestions
submitted_prompt = st.chat_input(
    "Nhập câu hỏi về tài liệu của bạn (tiếng Việt hoặc tiếng Anh)...",
    key="ai_chat_input",
    submit_mode="disable",
)

active_prompt = submitted_prompt
suggestions_slot = None
if not st.session_state.chat_messages:
    suggestions_slot = st.empty()
    with suggestions_slot.container():
        st.caption("Câu hỏi gợi ý dựa trên bộ tài liệu mẫu:")
        picked_label = st.pills(
            "Câu hỏi gợi ý",
            list(SAMPLE_CHAT_SUGGESTIONS.keys()),
            label_visibility="collapsed",
            key="chat_suggestion_pills",
        )
        if picked_label and not active_prompt:
            active_prompt = SAMPLE_CHAT_SUGGESTIONS[picked_label]

if active_prompt and active_prompt.strip():
    if suggestions_slot is not None:
        suggestions_slot.empty()

    clean_prompt = active_prompt.strip()
    user_msg_id = uuid.uuid4().hex
    st.session_state.chat_messages.append(
        {"id": user_msg_id, "role": "user", "content": clean_prompt}
    )
    with st.chat_message("user"):
        st.markdown(f"**Câu hỏi của bạn:** {clean_prompt}")

    with st.chat_message("assistant"):
        with st.spinner("Đang truy xuất bằng chứng và tổng hợp câu trả lời..."):
            try:
                rag_res = pipeline.ask(
                    clean_prompt,
                    enable_generation=bool(st.session_state.enable_generation),
                )
            except ValueError as exc:
                st.warning(str(exc), icon=":material/warning:")
                st.stop()
            except Exception:
                st.error(
                    "Đã xảy ra lỗi không mong muốn khi xử lý câu hỏi. Vui lòng thử lại.",
                    icon=":material/error:",
                )
                st.stop()

        if rag_res.generation_status == "success":
            st.session_state.gemini_live_status = "Đã kiểm chứng thành công"
        elif rag_res.generation_status not in ("disabled", "not_configured", "skipped_no_evidence"):
            st.session_state.gemini_live_status = f"Lỗi gần nhất: {rag_res.generation_status}"

        assistant_msg_id = uuid.uuid4().hex

    st.session_state.chat_messages.append(
        {
            "id": assistant_msg_id,
            "role": "assistant",
            "content": rag_res.answer,
            "rag_response": rag_res,
        }
    )
    st.rerun()

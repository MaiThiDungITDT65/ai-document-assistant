"""Shared UI components for sidebar status and source citation cards."""

from __future__ import annotations

from typing import Sequence

import streamlit as st

from src.config import APP_NAME, APP_SUBTITLE_VI, AppConfig
from src.models import SourceReference


def render_sidebar() -> None:
    """Render DocuMind AI branding, live session metrics, Gemini status, and privacy notice."""
    cfg: AppConfig = st.session_state.app_config
    docs = st.session_state.documents
    doc_chunks = st.session_state.doc_chunks
    store = st.session_state.vector_store
    llm_client = st.session_state.llm_client
    enable_gen: bool = st.session_state.enable_generation

    total_docs = len(docs)
    total_chunks = sum(len(chunks) for chunks in doc_chunks.values())
    if total_docs == 0:
        index_status = "Chưa có tài liệu"
    elif st.session_state.index_dirty:
        index_status = "Cần cập nhật chỉ mục"
    elif store.ntotal > 0:
        index_status = "Sẵn sàng truy xuất"
    else:
        index_status = "Chưa lập chỉ mục"

    if llm_client.is_available:
        gemini_cfg_status = "Đã cấu hình khóa API cục bộ"
        model_label = llm_client.current_model or "Tự động chọn khi chạy"
        mode_label = (
            "RAG (Truy xuất + Gemini)"
            if enable_gen
            else "Chế độ chỉ truy xuất (người dùng tắt)"
        )
    else:
        gemini_cfg_status = "Chưa cấu hình khóa API"
        model_label = "Không khả dụng"
        mode_label = "Chế độ chỉ truy xuất"

    with st.sidebar:
        st.markdown(f"### :material/auto_stories: {APP_NAME}")
        st.caption(APP_SUBTITLE_VI)
        st.divider()

        st.markdown("**Trạng thái kho tri thức**")
        col1, col2 = st.columns(2)
        col1.metric("Số tài liệu", total_docs, border=True)
        col2.metric("Số đoạn", total_chunks, border=True)
        st.caption(f"Chỉ mục FAISS: **{index_status}** ({store.ntotal} vector)")
        st.caption(
            f"Embedding: `{cfg.embeddings.model_name.split('/')[-1]}` "
            f"({cfg.embeddings.device.upper()}, {cfg.embeddings.embedding_dimension} chiều)"
        )

        st.divider()
        st.markdown("**Trạng thái sinh câu trả lời**")
        st.caption(f"Cấu hình Gemini: **{gemini_cfg_status}**")
        st.caption(f"Kiểm chứng phiên: **{st.session_state.gemini_live_status}**")
        st.caption(f"Mô hình: `{model_label}`")
        st.caption(f"Chế độ hiện tại: **{mode_label}**")

        with st.expander("Quyền riêng tư & dữ liệu", icon=":material/shield:"):
            st.write(
                "Tài liệu tải lên được xử lý cục bộ trong phiên hiện tại và không lưu trữ lâu dài trên đĩa. "
                "Khi bật sinh câu trả lời AI, câu hỏi, ngữ cảnh hội thoại giới hạn và các đoạn trích liên quan "
                "có thể được gửi tới Gemini API."
            )

        st.divider()
        st.caption("Tác giả: **Mai Thi Dung**")


def _render_single_source_card(
    src: SourceReference,
    *,
    active_doc_ids: set[str],
    is_cited: bool,
    card_idx: int,
) -> None:
    is_active = src.doc_id in active_doc_ids
    badge = ":blue[Được trích dẫn]" if is_cited else "Đoạn bổ sung"
    stale_note = "" if is_active else " · :orange[Tài liệu đã bị xóa khỏi phiên]"
    header = (
        f"{src.label} {src.doc_name} ({src.source_location}) — "
        f"Hạng #{src.rank} · Độ tương đồng {src.similarity:.4f}"
    )

    with st.expander(header, expanded=is_cited and card_idx == 0):
        st.caption(f"Phân loại: {badge} · Mã chunk: `{src.chunk_id}`{stale_note}")
        if not is_active:
            st.warning(
                "Tài liệu nguồn của đoạn trích dẫn này đã bị xóa khỏi thư viện hiện tại, "
                "chỉ hiển thị lại theo lịch sử hội thoại trước đó.",
                icon=":material/warning:",
            )
        st.text(src.text)


def render_source_evidence_cards(
    retrieved_sources: Sequence[SourceReference],
    cited_sources: Sequence[SourceReference],
    active_doc_ids: set[str],
    *,
    msg_id: str,
) -> None:
    """Render cited and additional retrieved evidence cards with similarity disclaimer."""
    if not retrieved_sources:
        return

    cited_ids = {src.source_id for src in cited_sources}
    cited_list = [src for src in retrieved_sources if src.source_id in cited_ids]
    extra_list = [src for src in retrieved_sources if src.source_id not in cited_ids]

    if cited_list:
        st.markdown("**Nguồn được trích dẫn**")
        for idx, src in enumerate(cited_list):
            _render_single_source_card(
                src, active_doc_ids=active_doc_ids, is_cited=True, card_idx=idx
            )

    if extra_list:
        label = (
            "Đoạn văn bản liên quan bổ sung"
            if cited_list
            else "Đoạn văn bản liên quan đã truy xuất"
        )
        st.markdown(f"**{label}**")
        for idx, src in enumerate(extra_list):
            _render_single_source_card(
                src, active_doc_ids=active_doc_ids, is_cited=False, card_idx=idx + len(cited_list)
            )

    st.caption(
        "Lưu ý: Độ tương đồng cosine phản ánh mức độ gần nhau trong không gian vector embedding, "
        "không phải điểm tin cậy hay xác suất đúng sự thật của câu trả lời."
    )

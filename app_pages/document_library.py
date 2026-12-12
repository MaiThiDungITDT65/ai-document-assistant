"""Page 1: Document upload, sample knowledge base, and FAISS index management."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import AppConfig
from src.models import Document
from src.ui.state import (
    add_uploaded_files,
    build_or_rebuild_index,
    clear_document_library,
    load_sample_knowledge_base,
    remove_single_document,
)

cfg: AppConfig = st.session_state.app_config
docs: dict[str, Document] = st.session_state.documents
doc_chunks = st.session_state.doc_chunks
store = st.session_state.vector_store
indexed_ids: set[str] = st.session_state.indexed_doc_ids

st.title("Thư viện tài liệu")
st.caption(
    "Tải lên, quản lý và lập chỉ mục tài liệu để xây dựng kho tri thức phục vụ hỏi đáp AI."
)

# 1. Overview metrics reflecting current session state
total_docs = len(docs)
total_chunks = sum(len(chunks) for chunks in doc_chunks.values())
total_vectors = store.ntotal

if total_docs == 0 or total_vectors == 0:
    index_state_label = "Chưa lập chỉ mục"
elif st.session_state.index_dirty:
    index_state_label = "Cần cập nhật"
else:
    index_state_label = "Sẵn sàng"

c1, c2, c3, c4 = st.columns([1, 1, 1, 1.45])
c1.metric("Số tài liệu", total_docs, border=True, height="stretch")
c2.metric("Số đoạn văn bản", total_chunks, border=True, height="stretch")
c3.metric("Số vector", total_vectors, border=True, height="stretch")
c4.metric("Trạng thái lập chỉ mục", index_state_label, border=True, height="stretch")

if st.session_state.index_dirty and total_docs > 0:
    st.warning(
        "Danh sách tài liệu đã thay đổi so với chỉ mục FAISS hiện tại. "
        "Hãy nhấn **Lập chỉ mục tài liệu** / **Cập nhật chỉ mục** trước khi đặt câu hỏi.",
        title="Chỉ mục chưa đồng bộ",
        icon=":material/sync_problem:",
    )

# 2. Sample knowledge base & index action bar
with st.container(border=True):
    st.subheader("Thao tác nhanh với kho tài liệu")
    st.caption(
        "Bộ tài liệu mẫu gồm 6 văn bản học thuật giả lập của trường giả tưởng "
        "Trường Đại học Kỹ thuật Minh Trí (MTTU), không phải quy định chính thức của bất kỳ tổ chức thực tế nào."
    )
    with st.container(horizontal=True):
        if st.button(
            "Tải bộ tài liệu mẫu",
            icon=":material/folder_copy:",
            key="btn_load_sample",
        ):
            added, skipped, msgs = load_sample_knowledge_base()
            if added > 0:
                st.success(
                    f"Đã nạp {added} tài liệu mẫu giả lập vào phiên làm việc. "
                    "Nhấn 'Lập chỉ mục tài liệu' để tạo embedding và chỉ mục FAISS.",
                    icon=":material/check_circle:",
                )
            elif skipped > 0:
                st.info(
                    "Toàn bộ 6 tài liệu mẫu đã có trong thư viện hiện tại (đã tránh nạp trùng lặp).",
                    icon=":material/info:",
                )
            for msg in msgs:
                st.warning(msg, icon=":material/warning:")
            if added > 0:
                st.rerun()

        index_btn_label = (
            "Cập nhật chỉ mục"
            if total_vectors > 0 and st.session_state.index_dirty
            else "Lập chỉ mục tài liệu"
        )
        if st.button(
            index_btn_label,
            type="primary",
            icon=":material/bolt:",
            disabled=(total_docs == 0),
            key="btn_build_index",
        ):
            progress_bar = st.progress(0, text="Đang bắt đầu lập chỉ mục...")

            def _on_progress(fraction: float, text: str) -> None:
                progress_bar.progress(int(fraction * 100), text=text)

            ok, status_msg = build_or_rebuild_index(progress_callback=_on_progress)
            progress_bar.empty()
            if ok:
                st.success(status_msg, icon=":material/check_circle:")
                st.rerun()
            else:
                st.error(status_msg, icon=":material/error:")

        if st.button(
            "Xóa toàn bộ thư viện",
            icon=":material/delete_sweep:",
            disabled=(total_docs == 0),
            key="btn_clear_library",
        ):
            st.session_state.confirm_clear_library = True

    if st.session_state.confirm_clear_library and total_docs > 0:
        with st.container(border=True):
            st.warning(
                "Xác nhận xóa toàn bộ tài liệu và làm sạch chỉ mục FAISS trong phiên này?",
                icon=":material/warning:",
            )
            with st.container(horizontal=True):
                if st.button(
                    "Xác nhận xóa tất cả",
                    type="primary",
                    key="btn_confirm_clear_library",
                ):
                    clear_document_library()
                    st.rerun()
                if st.button("Hủy thao tác", key="btn_cancel_clear_library"):
                    st.session_state.confirm_clear_library = False
                    st.rerun()

# 3. Multi-file upload section
with st.container(border=True):
    st.subheader("Tải lên tài liệu mới")
    st.caption(
        f"Hỗ trợ tệp PDF (.pdf), Word (.docx) và văn bản thuần (.txt UTF-8). "
        f"Giới hạn tối đa {cfg.documents.max_upload_size_mb} MB mỗi tệp và tối đa {cfg.documents.max_documents} tài liệu/phiên. "
        "Lưu ý: PDF dạng ảnh scan chưa hỗ trợ OCR."
    )
    uploaded_files = st.file_uploader(
        "Chọn một hoặc nhiều tệp tài liệu",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=True,
        key="doc_uploader",
    )
    if uploaded_files:
        outcomes = add_uploaded_files(uploaded_files)
        if outcomes:
            st.session_state.upload_feedback = outcomes
            if any(level == "success" for level, _, _ in outcomes):
                st.rerun()

    for level, _, msg in st.session_state.pop("upload_feedback", []):
        if level == "success":
            st.success(msg, icon=":material/check_circle:")
        elif level == "info":
            st.info(msg, icon=":material/info:")
        elif level == "warning":
            st.warning(msg, icon=":material/warning:")
        else:
            st.error(msg, icon=":material/error:")

# 4. Document library table, preview, and removal
st.subheader("Danh sách tài liệu trong phiên")
if not docs:
    st.info(
        "Thư viện hiện đang trống. Hãy tải lên tệp PDF, DOCX, TXT của bạn hoặc nhấn "
        "**Tải bộ tài liệu mẫu** ở trên để bắt đầu.",
        title="Chưa có tài liệu nào",
        icon=":material/library_books:",
    )
else:
    rows = []
    for doc_id, doc in docs.items():
        chunks = doc_chunks.get(doc_id, [])
        is_indexed = doc_id in indexed_ids
        if doc.doc_type == "pdf":
            unit_desc = f"{doc.page_count} trang"
        elif doc.doc_type == "docx":
            unit_desc = f"{doc.paragraph_count} đoạn văn"
        else:
            unit_desc = f"{doc.line_count} dòng"

        rows.append(
            {
                "Mã tài liệu": doc.doc_id,
                "Tên tệp": doc.name,
                "Định dạng": doc.doc_type.upper(),
                "Dung lượng (KB)": round(doc.size_bytes / 1024.0, 1),
                "Cấu trúc nguồn": unit_desc,
                "Số chunk": len(chunks) if is_indexed else 0,
                "Trạng thái xử lý": "Đã trích xuất",
                "Trạng thái chỉ mục": "Đã lập chỉ mục" if is_indexed else "Chờ lập chỉ mục",
            }
        )

    library_df = pd.DataFrame(rows)
    st.dataframe(
        library_df,
        hide_index=True,
        alt="Bảng thông tin các tài liệu đã nạp trong phiên làm việc",
    )

    with st.expander("Xem trước nội dung và xóa từng tài liệu", expanded=False):
        for doc_id, doc in list(docs.items()):
            with st.container(border=True):
                left_col, right_col = st.columns([5, 1], vertical_alignment="center")
                with left_col:
                    st.markdown(f"**{doc.name}** (`{doc.doc_id}` · {doc.doc_type.upper()})")
                    preview = doc.full_text[:420].replace("\n", " ")
                    if len(doc.full_text) > 420:
                        preview += " ..."
                    st.caption(preview)
                with right_col:
                    if st.button(
                        "Xóa",
                        icon=":material/delete:",
                        key=f"remove_doc_{doc_id}",
                        width="stretch",
                    ):
                        msg = remove_single_document(doc_id)
                        st.toast(msg)
                        st.rerun()

# 5. Privacy & data handling notice
with st.container(border=True):
    st.markdown("**Thông báo quyền riêng tư và xử lý dữ liệu**")
    st.caption(
        "• Tài liệu bạn tải lên được xử lý cục bộ trong phiên làm việc hiện tại và không lưu trữ lâu dài lên đĩa mặc định.\n"
        "• Khi bật sinh câu trả lời với Gemini, hệ thống chỉ gửi câu hỏi, lịch sử hội thoại giới hạn và các đoạn trích liên quan tới Gemini API (không gửi toàn bộ tệp gốc).\n"
        "• Không tải lên dữ liệu mật, thông tin cá nhân nhạy cảm hoặc tài liệu nội bộ chưa được cấp phép."
    )

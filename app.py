"""Main Streamlit entry point for DocuMind AI."""

from __future__ import annotations

import streamlit as st

from src.ui.components import render_sidebar
from src.ui.state import init_session_state

st.set_page_config(layout="wide")

init_session_state()

pages = [
    st.Page(
        "app_pages/document_library.py",
        title="Thư viện tài liệu",
        icon=":material/library_books:",
        help=(
            "Tải lên PDF/DOCX/TXT, nạp bộ tài liệu mẫu và lập chỉ mục vector FAISS "
            "cho phiên làm việc hiện tại."
        ),
    ),
    st.Page(
        "app_pages/ai_chat.py",
        title="Hỏi đáp AI",
        icon=":material/forum:",
        help=(
            "Đặt câu hỏi tiếng Việt hoặc tiếng Anh dựa trên tài liệu đã lập chỉ mục "
            "và kiểm tra nguồn trích dẫn."
        ),
    ),
    st.Page(
        "app_pages/retrieval_explorer.py",
        title="Truy xuất ngữ nghĩa",
        icon=":material/manage_search:",
        help=(
            "Thử nghiệm Top-k, ngưỡng tương đồng, biểu đồ cosine và kiểm tra từng chunk "
            "mà không cần Gemini API."
        ),
    ),
    st.Page(
        "app_pages/system_evaluation.py",
        title="Đánh giá hệ thống",
        icon=":material/analytics:",
        help=(
            "Xem kết quả benchmark 60 câu hỏi, so sánh Semantic FAISS với TF-IDF và "
            "phân tích câu hỏi ngoài phạm vi."
        ),
    ),
]

current_page = st.navigation(pages, position="sidebar")
render_sidebar()
current_page.run()

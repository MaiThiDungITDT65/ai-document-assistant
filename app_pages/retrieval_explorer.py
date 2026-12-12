"""Page 3: Semantic Retrieval Explorer and Tokenizer Chunk Inspector."""

from __future__ import annotations

import streamlit as st

from src.config import AppConfig
from src.models import Document, RetrievalResponse, TextChunk
from src.retriever import SemanticRetriever
from src.ui.evaluation_loader import build_explorer_similarity_chart
from src.ui.state import get_cached_embedder

st.title("Truy xuất ngữ nghĩa")
st.caption(
    "Khám phá cách hệ thống sử dụng Embedding và FAISS để tìm kiếm các đoạn tài liệu liên quan đến câu hỏi."
)

cfg: AppConfig = st.session_state.app_config
docs: dict[str, Document] = st.session_state.documents
doc_chunks: dict[str, list[TextChunk]] = st.session_state.doc_chunks
store = st.session_state.vector_store

st.info(
    "Trang này chạy hoàn toàn cục bộ bằng mô hình Embedding đa ngữ trên CPU và chỉ mục FAISS, "
    "không cần khóa Gemini API. Việc thay đổi Top-k hoặc ngưỡng tương đồng tại đây chỉ phục vụ "
    "khám phá tương tác, không làm thay đổi cấu hình đóng băng của bộ benchmark đánh giá.",
    icon=":material/info:",
)

if store.ntotal == 0:
    st.warning(
        "Chỉ mục FAISS hiện đang trống. Hãy vào trang **Thư viện tài liệu** để nạp tài liệu và lập chỉ mục trước.",
        icon=":material/library_books:",
    )
    if st.button("Đi tới Thư viện tài liệu", type="primary", key="btn_explorer_goto_lib"):
        st.switch_page("app_pages/document_library.py")
    st.stop()

doc_options = {doc.doc_id: doc.name for doc in docs.values() if doc.doc_id in store.document_ids}

with st.form("semantic_search_form", border=True):
    query = st.text_input(
        "Câu truy vấn tìm kiếm ngữ nghĩa",
        placeholder="Ví dụ: Học bổng trao đổi quốc tế yêu cầu IELTS bao nhiêu?",
        key="explorer_query_input",
    )
    col_k, col_thr, col_doc = st.columns([1, 1, 2])
    with col_k:
        top_k = st.slider(
            "Top-k kết quả",
            min_value=1,
            max_value=15,
            value=int(st.session_state.explorer_top_k),
            key="explorer_top_k_slider",
        )
    with col_thr:
        threshold = st.slider(
            "Ngưỡng tương đồng cosine",
            min_value=0.0,
            max_value=1.0,
            value=float(st.session_state.explorer_threshold),
            step=0.05,
            key="explorer_threshold_slider",
        )
    with col_doc:
        selected_doc_ids = st.multiselect(
            "Lọc theo tài liệu (tùy chọn)",
            options=list(doc_options.keys()),
            format_func=lambda did: doc_options.get(did, did),
            placeholder="Tất cả tài liệu đã lập chỉ mục",
            key="explorer_doc_filter",
        )

    submitted = st.form_submit_button(
        "Tìm kiếm ngữ nghĩa",
        type="primary",
        icon=":material/search:",
    )

if submitted:
    st.session_state.explorer_top_k = top_k
    st.session_state.explorer_threshold = threshold
    if not query.strip():
        st.warning("Vui lòng nhập từ khóa hoặc câu hỏi để tìm kiếm.", icon=":material/warning:")
    else:
        emb_service = get_cached_embedder(cfg)
        retriever = SemanticRetriever(
            emb_service,
            store,
            default_top_k=top_k,
            default_similarity_threshold=threshold,
        )
        filter_ids = selected_doc_ids if selected_doc_ids else None
        st.session_state.explorer_last_response = retriever.retrieve(
            query,
            top_k=top_k,
            similarity_threshold=threshold,
            doc_ids=filter_ids,
        )

last_resp: RetrievalResponse | None = st.session_state.explorer_last_response
if last_resp is not None:
    st.subheader("Kết quả truy xuất")
    top_sim = (
        f"{last_resp.results[0].similarity:.4f}" if last_resp.results else "Không có"
    )
    m1, m2, m3 = st.columns(3)
    m1.metric("Độ trễ truy xuất", f"{last_resp.latency_ms:.2f} ms", border=True, height="stretch")
    m2.metric("Số đoạn đạt ngưỡng", len(last_resp.results), border=True, height="stretch")
    m3.metric("Độ tương đồng cao nhất", top_sim, border=True, height="stretch")

    if not last_resp.results:
        st.warning(
            f"Không có đoạn văn bản nào đạt ngưỡng tương đồng >= {last_resp.similarity_threshold:.2f} "
            f"(trong {last_resp.total_candidates} ứng viên Top-{last_resp.top_k}). "
            "Hãy thử hạ ngưỡng hoặc đổi cách diễn đạt.",
            icon=":material/search_off:",
        )
    else:
        fig = build_explorer_similarity_chart(
            list(last_resp.results),
            last_resp.similarity_threshold,
        )
        st.plotly_chart(
            fig,
            alt="Biểu đồ thanh ngang điểm tương đồng cosine của các đoạn văn bản truy xuất được",
        )
        st.caption(
            "Lưu ý: Cosine similarity đo mức độ tương đồng ngữ nghĩa giữa vector câu hỏi và đoạn văn, "
            "không phải điểm tin cậy hay xác suất đúng sự thật."
        )

        chunk_token_map = {
            c.chunk_id: c.token_count
            for chunks in doc_chunks.values()
            for c in chunks
        }
        for item in last_resp.results:
            tok_cnt = chunk_token_map.get(item.chunk_id)
            tok_str = f" · {tok_cnt} token" if tok_cnt is not None else ""
            with st.container(border=True):
                st.markdown(
                    f"**#{item.rank} · {item.doc_name}** ({item.source_location}) — "
                    f"Độ tương đồng: `{item.similarity:.4f}`"
                )
                st.caption(
                    f"Mã chunk: `{item.chunk_id}` · Mã tài liệu: `{item.doc_id}`{tok_str}"
                )
                st.text(item.text)

st.divider()
st.subheader("Kiểm tra các đoạn chunk trong kho tài liệu")
inspect_doc_id = st.selectbox(
    "Chọn tài liệu để xem các chunk đã tách",
    options=list(doc_options.keys()),
    format_func=lambda did: doc_options.get(did, did),
    key="explorer_inspect_doc",
)
if inspect_doc_id and inspect_doc_id in doc_chunks:
    chunks = doc_chunks[inspect_doc_id]
    st.caption(
        f"Tài liệu `{doc_options.get(inspect_doc_id)}` được tách thành **{len(chunks)}** đoạn "
        f"(cấu hình hiện tại: {cfg.documents.chunk_size_tokens} token, "
        f"chồng lấp {cfg.documents.chunk_overlap_tokens} token)."
    )
    for c in chunks[:15]:
        with st.expander(
            f"{c.chunk_id} · {c.source_location} · {c.token_count} token",
            expanded=False,
        ):
            st.text(c.text)
    if len(chunks) > 15:
        st.caption(f"Đang hiển thị 15 / {len(chunks)} đoạn đầu tiên.")

with st.expander("Giải thích ngắn gọn cho sinh viên: Tìm kiếm từ khóa vs Tìm kiếm ngữ nghĩa"):
    st.markdown(
        "- **Tìm kiếm từ khóa (TF-IDF / khớp chữ)**: Đối chiếu sự trùng khớp ký tự hoặc từ vựng trực tiếp. "
        "Rất nhanh và chính xác khi hỏi đúng từ khóa có trong văn bản, nhưng khó xử lý khi người dùng diễn đạt khác đi hoặc hỏi bằng ngôn ngữ khác (Việt ↔ Anh).\n"
        "- **Tìm kiếm ngữ nghĩa (Embedding + FAISS)**: Tách tài liệu thành các đoạn không vượt quá giới hạn `128` token của mô hình `paraphrase-multilingual-MiniLM-L12-v2`, "
        "biến mỗi đoạn thành vector `384` chiều được chuẩn hóa L2, rồi dùng `FAISS IndexFlatIP` tính tích vô hướng (tương đương cosine similarity) để tìm đoạn gần nghĩa nhất."
    )

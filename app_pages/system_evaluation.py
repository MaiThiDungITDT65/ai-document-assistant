"""Page 4: Benchmark Retrieval Evaluation Dashboard loading actual Phase 4 artifacts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.evaluation_loader import (
    CATEGORY_LABELS_VI,
    build_benchmark_category_chart,
    build_category_comparison_chart,
    build_dev_config_chart,
    build_semantic_vs_lexical_chart,
    build_threshold_tradeoff_chart,
    load_evaluation_artifacts,
)

st.title("Đánh giá hệ thống RAG")
st.caption(
    "Phân tích hiệu quả truy xuất thông tin dựa trên bộ benchmark có chú thích bằng chứng và các kết quả thực nghiệm."
)

outputs_dir_str = str(st.session_state.outputs_dir)
artifacts = load_evaluation_artifacts(outputs_dir_str)

if not artifacts["available"]:
    st.error(artifacts["error"], title="Thiếu dữ liệu đánh giá", icon=":material/error:")
    st.info(
        "Hãy chạy lệnh sau trong Windows PowerShell tại thư mục gốc dự án để tạo lại toàn bộ tệp đánh giá thực nghiệm:"
    )
    st.code(".venv\\Scripts\\python.exe evaluate.py", language="powershell")
    st.stop()

summary = artifacts["summary"]
selected_cfg = artifacts["selected_config"]
results_df: pd.DataFrame = artifacts["results_df"]
config_df: pd.DataFrame = artifacts["config_df"]
category_df: pd.DataFrame = artifacts["category_df"]
threshold_df: pd.DataFrame = artifacts["threshold_df"]

meta = summary["benchmark_metadata"]
held_sem = summary["held_out_results"]["semantic_faiss"]
held_lex = summary["held_out_results"]["lexical_tfidf"]

# Section A — Benchmark overview
st.subheader("A. Tổng quan bộ benchmark")
a1, a2, a3, a4 = st.columns(4)
a1.metric("Số tài liệu mẫu", meta["num_documents"], border=True, height="stretch")
a2.metric("Số câu hỏi", meta["total_questions"], border=True, height="stretch")
a3.metric("Số đơn vị bằng chứng", meta["num_evidence_units"], border=True, height="stretch")
a4.metric("Số chunk (cấu hình chọn)", selected_cfg["num_chunks"], border=True, height="stretch")

b1, b2, b3, b4 = st.columns(4)
b1.metric("Tập Development", meta["dev_questions"], border=True, height="stretch")
b2.metric("Tập Held-out", meta["held_out_questions"], border=True, height="stretch")
b3.metric("Câu trả lời được", meta["answerable_questions"], border=True, height="stretch")
b4.metric("Câu ngoài phạm vi", meta["out_of_scope_questions"], border=True, height="stretch")

st.plotly_chart(
    build_benchmark_category_chart(results_df),
    alt="Biểu đồ phân bố 5 nhóm câu hỏi giữa tập Development (20) và Held-out (40)",
)
st.caption(
    "• Tập **Development** dùng để so sánh và chọn cấu hình chunking/ngưỡng; "
    "tập **Held-out** chỉ dùng một lần để đánh giá khách quan cuối cùng.\n"
    "• Đây là bộ benchmark tổng hợp quy mô nhỏ (6 tài liệu giả lập, 60 câu hỏi), "
    "không khẳng định khả năng tổng quát hóa cho mọi kho tài liệu thực tế."
)

# Section B — Held-out evaluation
st.divider()
st.subheader("B. Kết quả đánh giá trên tập Held-out (Truy xuất ngữ nghĩa)")
h1, h2, h3 = st.columns(3)
h1.metric("Recall@1", f"{held_sem['recall_at_1']:.2%}", border=True, height="stretch")
h2.metric("Recall@3", f"{held_sem['recall_at_3']:.2%}", border=True, height="stretch")
h3.metric("Recall@5", f"{held_sem['recall_at_5']:.2%}", border=True, height="stretch")

h4, h5 = st.columns(2)
h4.metric("MRR@5", f"{held_sem['mrr']:.4f}", border=True, height="stretch")
h5.metric("Độ trễ TB", f"{held_sem['mean_latency_ms']:.2f} ms", border=True, height="stretch")

st.caption(
    "Giải thích chỉ số: **Recall@k** đo tỷ lệ các đơn vị bằng chứng đúng được truy xuất trong Top-k đoạn đầu tiên "
    "(không phải độ chính xác câu trả lời của Gemini). **MRR@5** đo trung bình nghịch đảo thứ hạng của đoạn chứa bằng chứng đúng đầu tiên."
)

# Section C — Semantic vs Lexical comparison
st.divider()
st.subheader("C. So sánh Truy xuất ngữ nghĩa (MiniLM + FAISS) và Truy xuất từ khóa (TF-IDF)")
col_c1, col_c2 = st.columns(2)
with col_c1:
    st.plotly_chart(
        build_semantic_vs_lexical_chart(summary),
        alt="Biểu đồ so sánh Recall@1/3/5 và MRR@5 giữa Semantic FAISS và TF-IDF trên tập Held-out",
    )
with col_c2:
    st.plotly_chart(
        build_category_comparison_chart(category_df),
        alt="Biểu đồ hiệu quả truy xuất theo nhóm câu hỏi trên tập Held-out",
    )

comp_table = pd.DataFrame(
    [
        {
            "Phương pháp": "Semantic (MiniLM + FAISS)",
            "Recall@1": round(held_sem["recall_at_1"], 4),
            "Recall@3": round(held_sem["recall_at_3"], 4),
            "Recall@5": round(held_sem["recall_at_5"], 4),
            "MRR@5": round(held_sem["mrr"], 4),
            "Độ trễ TB (ms)": round(held_sem["mean_latency_ms"], 2),
        },
        {
            "Phương pháp": "Lexical (TF-IDF char n-gram)",
            "Recall@1": round(held_lex["recall_at_1"], 4),
            "Recall@3": round(held_lex["recall_at_3"], 4),
            "Recall@5": round(held_lex["recall_at_5"], 4),
            "MRR@5": round(held_lex["mrr"], 4),
            "Độ trễ TB (ms)": round(held_lex["mean_latency_ms"], 2),
        },
    ]
)
st.dataframe(
    comp_table,
    hide_index=True,
    alt="Bảng so sánh tổng hợp giữa Semantic FAISS và TF-IDF trên tập Held-out",
)
st.caption(
    "Quan sát thực nghiệm: **Semantic (FAISS)** vượt trội rõ rệt ở nhóm câu hỏi chéo ngôn ngữ Việt–Anh "
    "và có Recall@3/Recall@5 cao hơn. Ngược lại, **TF-IDF** đạt Recall@1 và MRR cao hơn trên câu hỏi khớp từ khóa trực tiếp "
    "cùng ngôn ngữ và có độ trễ thấp hơn (~0.90 ms so với ~22.63 ms)."
)

# Section D — Development configuration comparison
st.divider()
st.subheader("D. So sánh cấu hình chunking trên tập Development")
st.plotly_chart(
    build_dev_config_chart(config_df),
    alt="Biểu đồ so sánh Recall và MRR của 4 cấu hình chunking A, B, C, D trên tập Development",
)
dev_sem_df = config_df[
    (config_df["split"] == "dev") & (config_df["retriever_type"] == "semantic_faiss")
][
    [
        "config_id",
        "chunk_size",
        "chunk_overlap",
        "num_chunks",
        "max_chunk_tokens",
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "mrr",
        "mean_latency_ms",
    ]
].rename(
    columns={
        "config_id": "Cấu hình",
        "chunk_size": "Chunk size",
        "chunk_overlap": "Overlap",
        "num_chunks": "Số chunk",
        "max_chunk_tokens": "Token tối đa",
        "recall_at_1": "Recall@1",
        "recall_at_3": "Recall@3",
        "recall_at_5": "Recall@5",
        "mrr": "MRR@5",
        "mean_latency_ms": "Độ trễ TB (ms)",
    }
)
st.dataframe(
    dev_sem_df,
    hide_index=True,
    alt="Bảng so sánh 4 cấu hình chunking trên tập Development",
)
st.success(
    f"**Cấu hình được chọn ({selected_cfg['selected_config_id']})**: "
    f"`chunk_size={selected_cfg['chunk_size']}`, `chunk_overlap={selected_cfg['chunk_overlap']}`, "
    f"`top_k={selected_cfg['top_k']}`, `threshold={selected_cfg['similarity_threshold']}`.\n\n"
    f"{selected_cfg['selection_rationale']} *(Lưu ý: đây là cấu hình phù hợp trên tập Development giả lập, không phải tối ưu phổ quát cho mọi dữ liệu.)*",
    icon=":material/check_circle:",
)

# Section E — Similarity threshold & out-of-scope analysis
st.divider()
st.subheader("E. Phân tích ngưỡng tương đồng và câu hỏi ngoài phạm vi")
st.plotly_chart(
    build_threshold_tradeoff_chart(threshold_df),
    alt="Biểu đồ ảnh hưởng của ngưỡng tương đồng cosine đến tỷ lệ chấp nhận và từ chối ngoài phạm vi",
)
thr_display = threshold_df.rename(
    columns={
        "split": "Tập",
        "threshold": "Ngưỡng",
        "answerable_acceptance_rate": "Chấp nhận câu trả lời được",
        "answerable_false_rejection_rate": "Từ chối nhầm",
        "oos_rejection_rate": "Từ chối ngoài phạm vi",
        "oos_false_acceptance_rate": "Chấp nhận nhầm ngoài phạm vi",
        "operational_recall_at_5": "Operational Recall@5",
    }
)
st.dataframe(
    thr_display,
    hide_index=True,
    alt="Bảng phân tích ngưỡng tương đồng trên tập Development và Held-out",
)
if float(held_sem.get("oos_rejection_rate", 1.0)) == 0.0:
    st.warning(
        f"Tại ngưỡng đã chọn `{held_sem['threshold']}`, tỷ lệ từ chối 7 câu hỏi ngoài phạm vi trên tập Held-out là **0.00%** "
        "(chấp nhận nhầm 7/7 câu do câu hỏi chứa nhiều từ khóa học thuật cùng miền).\n\n"
        "Ngưỡng tương đồng cosine chưa đủ để xác định câu hỏi có thể trả lời hay không. "
        "Các câu hỏi ngoài phạm vi nhưng cùng chủ đề vẫn có thể truy xuất được đoạn văn liên quan. "
        "Kết quả này phản ánh giới hạn của bước truy xuất, không trực tiếp đo khả năng từ chối trả lời của Gemini.",
        title="Giới hạn quan trọng của lọc ngưỡng cosine",
        icon=":material/warning:",
    )

# Section F — Per-question evaluation & failure inspection
st.divider()
st.subheader("F. Kết quả chi tiết từng câu hỏi và phân tích trường hợp khó")
f1, f2, f3, f4, f5 = st.columns(5)
with f1:
    split_filter = st.selectbox("Tập dữ liệu", ["Tất cả", "held_out", "dev"], key="eval_split_f")
with f2:
    ret_filter = st.selectbox(
        "Phương pháp", ["semantic_faiss", "lexical_tfidf", "Tất cả"], key="eval_ret_f"
    )
with f3:
    cat_opts = ["Tất cả"] + list(CATEGORY_LABELS_VI.keys())
    cat_filter = st.selectbox(
        "Nhóm câu hỏi",
        cat_opts,
        format_func=lambda c: CATEGORY_LABELS_VI.get(c, c),
        key="eval_cat_f",
    )
with f4:
    ans_filter = st.selectbox(
        "Loại câu hỏi", ["Tất cả", "Trả lời được", "Ngoài phạm vi"], key="eval_ans_f"
    )
with f5:
    outcome_filter = st.selectbox(
        "Trạng thái Recall@5",
        ["Tất cả", "Đạt đủ (Recall@5 = 1.0)", "Chưa đủ (Recall@5 < 1.0)"],
        key="eval_out_f",
    )

filtered = results_df.copy()
if split_filter != "Tất cả":
    filtered = filtered[filtered["split"] == split_filter]
if ret_filter != "Tất cả":
    filtered = filtered[filtered["retriever_type"] == ret_filter]
if cat_filter != "Tất cả":
    filtered = filtered[filtered["category"] == cat_filter]
if ans_filter == "Trả lời được":
    filtered = filtered[filtered["answerable"] == True]  # noqa: E712
elif ans_filter == "Ngoài phạm vi":
    filtered = filtered[filtered["answerable"] == False]  # noqa: E712

if outcome_filter == "Đạt đủ (Recall@5 = 1.0)":
    filtered = filtered[
        (filtered["answerable"] == True) & (filtered["recall_at_5"].fillna(0.0) >= 0.9999)  # noqa: E712
    ]
elif outcome_filter == "Chưa đủ (Recall@5 < 1.0)":
    filtered = filtered[
        (filtered["answerable"] == True) & (filtered["recall_at_5"].fillna(0.0) < 0.9999)  # noqa: E712
    ]

display_cols = [
    c
    for c in (
        "question_id",
        "split",
        "retriever_type",
        "category",
        "answerable",
        "question",
        "ground_truth_evidence_ids",
        "retrieved_relevant_evidence_ids",
        "recall_at_1",
        "recall_at_3",
        "recall_at_5",
        "mrr",
        "top1_score",
        "total_latency_ms",
    )
    if c in filtered.columns
]
st.dataframe(
    filtered[display_cols],
    hide_index=True,
    alt="Bảng kết quả truy xuất chi tiết theo từng câu hỏi sau khi lọc",
)

with st.expander("Phân tích các trường hợp truy xuất khó / thất bại tiêu biểu"):
    hard_ids = ("Q25", "Q51", "Q52")
    hard_rows = results_df[
        (results_df["question_id"].isin(hard_ids))
        & (results_df["retriever_type"] == "semantic_faiss")
    ]
    if not hard_rows.empty:
        for _, row in hard_rows.iterrows():
            st.markdown(
                f"- **{row['question_id']}** ({row['category']}): {row['question']}  \n"
                f"  Bằng chứng kỳ vọng: `{row['ground_truth_evidence_ids']}` · "
                f"Truy xuất được: `{row['retrieved_relevant_evidence_ids'] or 'Không có'}` · "
                f"Recall@5: `{row['recall_at_5']}` · Top-1 score: `{row['top1_score']}`"
            )
        st.caption(
            "Nhận xét: Q25 thất bại do mục quy định học bổng bị tách đôi qua ranh giới chunk 120 token; "
            "Q51 và Q52 mới tìm được 1/2 bằng chứng trong Top-5 do từ khóa chung kéo tài liệu khác xen vào thứ hạng cao."
        )
    else:
        st.caption("Không có dữ liệu chi tiết cho các câu hỏi mẫu khó.")

# Section G — Generation smoke test disclosure
st.divider()
st.subheader("G. Kiểm chứng tích hợp Gemini (tách biệt khỏi benchmark truy xuất)")
st.info(
    "Trong Phase 3, hệ thống đã thực hiện **4 lượt kiểm thử tích hợp nhỏ (live smoke test)** với `gemini-2.5-flash` "
    "trên dữ liệu giả lập (hỏi đáp tiếng Việt, hỏi đáp chéo ngôn ngữ, xử lý thiếu bằng chứng và nội dung chứa chỉ thị chèn giả). "
    "Các lượt thử nghiệm này chỉ xác nhận tích hợp kỹ thuật đầu cuối, **không phải** bộ đánh giá định lượng độ chính xác câu trả lời của LLM.",
    icon=":material/verified:",
)

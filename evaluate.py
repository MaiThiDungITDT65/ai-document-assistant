"""Reproducible CLI entry point for DocuMind AI retrieval evaluation."""

from __future__ import annotations

import json
from pathlib import Path

from src.config import load_config
from src.evaluation import run_evaluation_pipeline


def main() -> None:
    """Execute the full Phase 4 retrieval evaluation pipeline and print summary metrics."""
    cfg = load_config()
    summary = run_evaluation_pipeline(cfg)

    sel = summary["selected_configuration"]
    sem = summary["held_out_results"]["semantic_faiss"]
    lex = summary["held_out_results"]["lexical_tfidf"]

    print("=== KẾT QUẢ CHỌN CẤU HÌNH TRÊN TẬP DEVELOPMENT ===")
    print(
        f"Cấu hình được chọn: {sel['selected_config_id']} "
        f"(chunk_size={sel['chunk_size']}, chunk_overlap={sel['chunk_overlap']}, "
        f"threshold={sel['similarity_threshold']}, chunks={sel['num_chunks']})"
    )
    print(f"Lý do: {sel['selection_rationale']}")
    print()
    print("=== KẾT QUẢ TRÊN TẬP HELD-OUT (40 CÂU HỎI) ===")
    print(
        f"Semantic (MiniLM + FAISS): Recall@1={sem['recall_at_1']:.4f}, "
        f"Recall@3={sem['recall_at_3']:.4f}, Recall@5={sem['recall_at_5']:.4f}, "
        f"MRR={sem['mrr']:.4f}, MeanLat={sem['mean_latency_ms']:.2f} ms, "
        f"AnswerableAcc={sem['answerable_acceptance_rate']:.2%}, "
        f"OOSReject={sem['oos_rejection_rate']:.2%}"
    )
    print(
        f"Lexical (TF-IDF char n-gram): Recall@1={lex['recall_at_1']:.4f}, "
        f"Recall@3={lex['recall_at_3']:.4f}, Recall@5={lex['recall_at_5']:.4f}, "
        f"MRR={lex['mrr']:.4f}, MeanLat={lex['mean_latency_ms']:.2f} ms"
    )
    print()
    print("Đã lưu báo cáo tại:", Path(cfg.paths.outputs_dir))
    print(json.dumps(summary["outputs"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

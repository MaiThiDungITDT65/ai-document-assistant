"""Unit and consistency tests for Phase 4 benchmark, metrics, baseline, and outputs."""

from __future__ import annotations

import json
import statistics
from collections import Counter
from pathlib import Path

import pandas as pd
import pytest

from src.config import load_config
from src.evaluation import (
    TfidfLexicalRetriever,
    aggregate_positive_metrics,
    compute_question_metrics,
    compute_threshold_metrics,
    load_benchmark_questions,
    load_evidence_annotations,
    load_sample_documents,
    match_chunk_to_evidences,
    select_chunking_configuration,
    select_similarity_threshold,
    verify_annotations_against_documents,
)
from src.models import TextChunk
from src.text_splitter import TokenizerTextSplitter


def _chunk(
    chunk_id: str,
    doc_name: str,
    text: str,
    *,
    page_number: int | None = None,
) -> TextChunk:
    return TextChunk(
        chunk_id=chunk_id,
        doc_id="doc_test",
        doc_name=doc_name,
        doc_type="pdf" if page_number is not None else "txt",
        chunk_index=0,
        text=text,
        token_count=20,
        page_number=page_number,
        source_location=f"Trang {page_number}" if page_number else "Dòng 1",
    )


def test_sample_documents_and_annotations_integrity(cached_embedding_service) -> None:
    """Verify all 6 sample documents load cleanly, fit token limits, and match all 55 evidences."""
    cfg = load_config()
    docs = load_sample_documents(cfg.paths.sample_documents_dir)
    assert len(docs) == 6
    assert [d.name for d in docs] == sorted(
        [
            "quy_dinh_thu_vien.pdf",
            "quy_dinh_hoc_bong.docx",
            "huong_dan_dang_ky_hoc_phan.txt",
            "chuong_trinh_dao_tao_ai.pdf",
            "hoat_dong_cau_lac_bo.docx",
            "international_exchange_program.txt",
        ]
    )

    for doc in docs:
        assert "Tài liệu giả lập phục vụ mục đích minh họa và kiểm thử hệ thống." in doc.full_text

    splitter = TokenizerTextSplitter(
        cached_embedding_service.tokenizer,
        max_seq_length=cached_embedding_service.max_seq_length,
        chunk_size=cfg.documents.chunk_size_tokens,
        chunk_overlap=cfg.documents.chunk_overlap_tokens,
    )
    chunks = splitter.split_documents(docs)
    assert 60 <= len(chunks) <= 150
    assert all(c.token_count <= 128 for c in chunks)

    ev_map = load_evidence_annotations(cfg.paths.evaluation_dir / "evidence_annotations.json")
    assert len(ev_map) >= 45
    verify_annotations_against_documents(docs, ev_map)


def test_benchmark_schema_splits_and_category_distribution() -> None:
    """Verify 60 frozen benchmark questions with exact category and dev/held-out counts."""
    cfg = load_config()
    ev_map = load_evidence_annotations(cfg.paths.evaluation_dir / "evidence_annotations.json")
    questions = load_benchmark_questions(cfg.paths.evaluation_dir / "benchmark_questions.json")

    assert len(questions) == 60
    assert Counter(q.category for q in questions) == {
        "direct_factual": 18,
        "paraphrased": 14,
        "cross_language": 10,
        "multi_evidence": 8,
        "out_of_scope": 10,
    }
    assert Counter(q.split for q in questions) == {"dev": 20, "held_out": 40}

    dev_oos = sum(1 for q in questions if q.split == "dev" and not q.answerable)
    held_oos = sum(1 for q in questions if q.split == "held_out" and not q.answerable)
    assert dev_oos == 3
    assert held_oos == 7

    for q in questions:
        assert q.question.strip() != ""
        if q.answerable:
            assert len(q.relevant_evidence_ids) >= 1
            for eid in q.relevant_evidence_ids:
                assert eid in ev_map
            if q.category == "multi_evidence":
                assert len(q.relevant_evidence_ids) >= 2
        else:
            assert q.category == "out_of_scope"
            assert q.relevant_evidence_ids == ()
            assert q.relevant_document_ids == ()


def test_source_evidence_mapping_rejects_tiny_overlap_and_wrong_page() -> None:
    """Evidence mapper credits substantive coverage and rejects tiny or wrong-page overlaps."""
    from src.evaluation import EvidenceUnit

    ev = EvidenceUnit(
        evidence_id="LIB_E04",
        doc_id="doc_lib",
        doc_filename="quy_dinh_thu_vien.pdf",
        source_location="Trang 2",
        page_number=2,
        evidence_text="Sinh viên bậc đại học được mượn tối đa 5 cuốn sách giáo trình trong 14 ngày",
        start_char=0,
        end_char=72,
    )

    good = _chunk(
        "c1",
        "quy_dinh_thu_vien.pdf",
        "Mục 3: Sinh viên bậc đại học được mượn tối đa 5 cuốn sách giáo trình trong 14 ngày.",
        page_number=2,
    )
    wrong_page = _chunk("c2", "quy_dinh_thu_vien.pdf", good.text, page_number=1)
    wrong_doc = _chunk("c3", "other.pdf", good.text, page_number=2)
    tiny_overlap = _chunk(
        "c4",
        "quy_dinh_thu_vien.pdf",
        "Sinh viên bậc đại học cần giữ im lặng trong phòng đọc yên tĩnh.",
        page_number=2,
    )

    assert match_chunk_to_evidences(good, [ev]) == ("LIB_E04",)
    assert match_chunk_to_evidences(wrong_page, [ev]) == ()
    assert match_chunk_to_evidences(wrong_doc, [ev]) == ()
    assert match_chunk_to_evidences(tiny_overlap, [ev]) == ()


def test_exact_recall_deduplication_mrr_and_oos_exclusion() -> None:
    """Verify exact Recall@1/3/5, multi-evidence partial recall, duplicate dedup, and MRR."""
    # Multi-evidence query needing E1 and E2:
    # Rank 1 has E1, Rank 2 ALSO has E1 (duplicate!), Rank 3 irrelevant, Rank 4 has E2.
    m1 = compute_question_metrics([["E1"], ["E1"], [], ["E2"], []], ["E1", "E2"])
    assert m1["recall_at_1"] == pytest.approx(0.5)
    assert m1["recall_at_3"] == pytest.approx(0.5)  # Duplicate E1 must NOT inflate Recall@3 to 1.0!
    assert m1["recall_at_5"] == pytest.approx(1.0)
    assert m1["hit_at_1"] == 1.0
    assert m1["mrr"] == pytest.approx(1.0)

    # First relevant at rank 3 -> MRR = 1/3
    m2 = compute_question_metrics([[], [], ["E1"], [], []], ["E1"])
    assert m2["recall_at_1"] == pytest.approx(0.0)
    assert m2["recall_at_3"] == pytest.approx(1.0)
    assert m2["mrr"] == pytest.approx(1.0 / 3.0)

    # Missing relevant results -> Recall=0, MRR=0
    m3 = compute_question_metrics([["E9"], [], [], [], []], ["E1"])
    assert m3["recall_at_5"] == pytest.approx(0.0)
    assert m3["mrr"] == pytest.approx(0.0)

    # Aggregation must exclude out-of-scope rows from Recall/MRR denominators
    rows = [
        {"answerable": True, "total_latency_ms": 10.0, **m1},
        {"answerable": True, "total_latency_ms": 20.0, **m2},
        {
            "answerable": False,
            "total_latency_ms": 30.0,
            "recall_at_1": None,
            "recall_at_3": None,
            "recall_at_5": None,
            "hit_at_1": None,
            "hit_at_3": None,
            "hit_at_5": None,
            "mrr": None,
        },
    ]
    agg = aggregate_positive_metrics(rows)
    assert agg["count"] == 2
    assert agg["recall_at_1"] == pytest.approx(0.25)
    assert agg["recall_at_5"] == pytest.approx(1.0)
    assert agg["mrr"] == pytest.approx((1.0 + 1.0 / 3.0) / 2.0)


def test_threshold_boundary_and_dev_only_selection() -> None:
    """Verify threshold >= boundary, OOS metrics, and deterministic dev-only config selection."""
    rows = [
        {
            "answerable": True,
            "top1_score": 0.35,  # Exact boundary: must be accepted at 0.35, rejected at 0.45.
            "ground_truth_evidence_ids": ["E1"],
            "top5_scores": [0.35, 0.20],
            "top5_chunk_evidence_ids": [["E1"], []],
        },
        {
            "answerable": False,
            "top1_score": 0.349,  # Just below 0.35: must be rejected at 0.35.
            "ground_truth_evidence_ids": [],
            "top5_scores": [0.349],
            "top5_chunk_evidence_ids": [[]],
        },
    ]
    thr_metrics = compute_threshold_metrics(rows, thresholds=(0.35, 0.45), split_name="dev")
    at_35, at_45 = thr_metrics[0], thr_metrics[1]

    assert at_35["answerable_acceptance_rate"] == pytest.approx(1.0)
    assert at_35["oos_rejection_rate"] == pytest.approx(1.0)
    assert at_35["operational_recall_at_5"] == pytest.approx(1.0)

    assert at_45["answerable_acceptance_rate"] == pytest.approx(0.0)
    assert at_45["answerable_false_rejection_rate"] == pytest.approx(1.0)
    assert at_45["oos_rejection_rate"] == pytest.approx(1.0)
    assert at_45["operational_recall_at_5"] == pytest.approx(0.0)

    selected_cfg = select_chunking_configuration(
        [
            {"config_id": "A", "recall_at_5": 0.85, "mrr": 0.70, "recall_at_3": 0.80, "mean_latency_ms": 20.0, "num_chunks": 100},
            {"config_id": "B", "recall_at_5": 0.90, "mrr": 0.75, "recall_at_3": 0.85, "mean_latency_ms": 25.0, "num_chunks": 80},
            {"config_id": "C", "recall_at_5": 0.90, "mrr": 0.80, "recall_at_3": 0.85, "mean_latency_ms": 22.0, "num_chunks": 70},
        ]
    )
    assert selected_cfg["config_id"] == "C"

    selected_thr = select_similarity_threshold(thr_metrics)
    assert selected_thr["threshold"] == pytest.approx(0.35)


def test_tfidf_lexical_baseline_behavior() -> None:
    """Verify TF-IDF char n-gram baseline ranks exact Vietnamese keyword match highest."""
    chunks = [
        _chunk("c1", "lib.txt", "Sinh viên được mượn tối đa 5 cuốn sách giáo trình trong 14 ngày."),
        _chunk("c2", "club.txt", "Câu lạc bộ Robotics sinh hoạt vào sáng Chủ nhật hàng tuần."),
    ]
    lex = TfidfLexicalRetriever(chunks)
    matches, latency = lex.search("mượn tối đa bao nhiêu cuốn sách", top_k=2)
    assert latency >= 0.0
    assert len(matches) == 2
    assert matches[0][0].chunk_id == "c1"
    assert matches[0][1] > matches[1][1]


def test_saved_evaluation_outputs_consistency_and_plots() -> None:
    """Verify saved evaluation_summary.json matches recomputed evaluation_results.csv and plots exist."""
    cfg = load_config()
    outputs_dir = cfg.paths.outputs_dir

    summary = json.loads((outputs_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    selected = json.loads((outputs_dir / "selected_config.json").read_text(encoding="utf-8"))
    results_df = pd.read_csv(outputs_dir / "evaluation_results.csv")
    config_df = pd.read_csv(outputs_dir / "configuration_comparison.csv")
    cat_df = pd.read_csv(outputs_dir / "category_metrics.csv")
    thr_df = pd.read_csv(outputs_dir / "threshold_analysis.csv")

    assert len(config_df) == 8  # 4 configs x (semantic + lexical) on dev
    assert len(cat_df) >= 8
    assert len(thr_df) == 8  # 4 thresholds x (dev + held_out)
    assert summary["selected_configuration"]["selected_config_id"] == selected["selected_config_id"]

    # Recompute held-out semantic metrics directly from per-question CSV
    held_sem = results_df[
        (results_df["split"] == "held_out") & (results_df["retriever_type"] == "semantic_faiss")
    ]
    assert len(held_sem) == 40
    pos_sem = held_sem[held_sem["answerable"]]
    assert len(pos_sem) == 33

    recomputed = summary["held_out_results"]["semantic_faiss"]
    assert float(pos_sem["recall_at_1"].mean()) == pytest.approx(recomputed["recall_at_1"], abs=1e-4)
    assert float(pos_sem["recall_at_3"].mean()) == pytest.approx(recomputed["recall_at_3"], abs=1e-4)
    assert float(pos_sem["recall_at_5"].mean()) == pytest.approx(recomputed["recall_at_5"], abs=1e-4)
    assert float(pos_sem["mrr"].mean()) == pytest.approx(recomputed["mrr"], abs=1e-4)
    assert statistics.mean(held_sem["total_latency_ms"]) == pytest.approx(
        recomputed["mean_latency_ms"], abs=0.05
    )

    for rel_plot in summary["outputs"]["plots"]:
        plot_path = cfg.paths.project_root / rel_plot
        assert plot_path.is_file()
        html = plot_path.read_text(encoding="utf-8")
        assert "plotly" in html.lower()

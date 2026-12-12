"""Reproducible retrieval evaluation pipeline, metrics, TF-IDF baseline, and Plotly charts."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Final, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import AppConfig, load_config
from src.document_loader import load_document
from src.embeddings import EmbeddingService
from src.models import Document, TextChunk
from src.text_splitter import TokenizerTextSplitter
from src.vector_store import FaissVectorStore

MRR_MAX_DEPTH: Final[int] = 5
TOP_K_VALUES: Final[tuple[int, ...]] = (1, 3, 5)
CANDIDATE_THRESHOLDS: Final[tuple[float, ...]] = (0.25, 0.35, 0.45, 0.55)

CHUNKING_CONFIGS: Final[tuple[dict[str, Any], ...]] = (
    {"config_id": "Config A", "chunk_size": 64, "chunk_overlap": 16},
    {"config_id": "Config B", "chunk_size": 96, "chunk_overlap": 24},
    {"config_id": "Config C", "chunk_size": 110, "chunk_overlap": 25},
    {"config_id": "Config D", "chunk_size": 120, "chunk_overlap": 30},
)

_NAVY = "#0F294A"
_BLUE = "#1D4ED8"
_BLUE_LIGHT = "#60A5FA"
_SLATE = "#64748B"
_TEAL = "#0D9488"
_AMBER = "#D97706"
_GRID = "#E2E8F0"


@dataclass(frozen=True)
class EvidenceUnit:
    """Stable ground-truth passage annotation independent of chunk boundaries."""

    evidence_id: str
    doc_id: str
    doc_filename: str
    source_location: str
    page_number: int | None
    evidence_text: str
    start_char: int
    end_char: int


@dataclass(frozen=True)
class BenchmarkQuestion:
    """Annotated retrieval benchmark question with fixed split assignment."""

    question_id: str
    question: str
    category: str
    language: str
    answerable: bool
    relevant_document_ids: tuple[str, ...]
    relevant_evidence_ids: tuple[str, ...]
    expected_answer: str
    split: str


def _norm_ws(text: str) -> str:
    """Collapse line-wrap whitespace and lowercase for deterministic evidence matching."""
    return " ".join(text.lower().split())


def load_sample_documents(sample_dir: Path) -> list[Document]:
    """Load and sort all supported sample documents from `sample_dir`."""
    docs: list[Document] = []
    for path in sorted(sample_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".pdf", ".docx", ".txt"}:
            docs.append(load_document(path))
    if not docs:
        raise FileNotFoundError(f"Không tìm thấy tài liệu mẫu nào trong '{sample_dir}'.")
    return docs


def load_evidence_annotations(path: Path) -> dict[str, EvidenceUnit]:
    """Load stable evidence annotations keyed by `evidence_id`."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    units: dict[str, EvidenceUnit] = {}
    for item in raw:
        unit = EvidenceUnit(
            evidence_id=item["evidence_id"],
            doc_id=item["doc_id"],
            doc_filename=item["doc_filename"],
            source_location=item["source_location"],
            page_number=item.get("page_number"),
            evidence_text=item["evidence_text"],
            start_char=int(item["start_char"]),
            end_char=int(item["end_char"]),
        )
        units[unit.evidence_id] = unit
    return units


def load_benchmark_questions(path: Path) -> list[BenchmarkQuestion]:
    """Load frozen benchmark questions preserving order and split metadata."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    questions: list[BenchmarkQuestion] = []
    for item in raw:
        questions.append(
            BenchmarkQuestion(
                question_id=item["question_id"],
                question=item["question"],
                category=item["category"],
                language=item["language"],
                answerable=bool(item["answerable"]),
                relevant_document_ids=tuple(item["relevant_document_ids"]),
                relevant_evidence_ids=tuple(item["relevant_evidence_ids"]),
                expected_answer=item["expected_answer"],
                split=item["split"],
            )
        )
    return questions


def verify_annotations_against_documents(
    documents: Sequence[Document],
    evidence_map: dict[str, EvidenceUnit],
) -> None:
    """Verify every annotated evidence passage exists verbatim inside its source document."""
    docs_by_name = {doc.name: doc for doc in documents}
    for ev_id, ev in evidence_map.items():
        if ev.doc_filename not in docs_by_name:
            raise ValueError(f"Thiếu tài liệu '{ev.doc_filename}' cho bằng chứng '{ev_id}'.")
        doc = docs_by_name[ev.doc_filename]
        ev_norm = _norm_ws(ev.evidence_text)
        matched = any(
            (ev.page_number is None or seg.page_number == ev.page_number)
            and ev_norm in _norm_ws(seg.text)
            for seg in doc.segments
        )
        if not matched:
            raise ValueError(
                f"Bằng chứng '{ev_id}' không khớp nguyên văn trong tài liệu '{ev.doc_filename}'."
            )


def match_chunk_to_evidences(
    chunk: TextChunk,
    candidate_evidences: Sequence[EvidenceUnit],
    *,
    min_token_coverage: float = 0.70,
    min_contiguous_ratio: float = 0.55,
) -> tuple[str, ...]:
    """Map a retrieved chunk deterministically to ground-truth evidence IDs it substantively covers.

    A chunk matches an evidence unit only if it originates from the same document (and same
    PDF page when applicable) AND either contains the full normalized evidence passage or
    covers at least ``min_token_coverage`` of evidence tokens with ``min_contiguous_ratio``
    contiguous substring alignment.
    """
    chunk_norm = _norm_ws(chunk.text)
    if not chunk_norm:
        return ()

    chunk_tokens = set(chunk_norm.split())
    matched_ids: list[str] = []

    for ev in candidate_evidences:
        if chunk.doc_name != ev.doc_filename:
            continue
        if ev.page_number is not None and chunk.page_number != ev.page_number:
            continue

        ev_norm = _norm_ws(ev.evidence_text)
        if not ev_norm:
            continue

        if ev_norm in chunk_norm:
            matched_ids.append(ev.evidence_id)
            continue

        # Support cases where a long evidence passage spans chunk boundaries when chunk_size is small (e.g. 64 tokens).
        ev_tokens = [tok for tok in ev_norm.split() if len(tok) >= 2 or tok.isdigit()]
        if not ev_tokens:
            continue
        token_coverage = sum(1 for tok in ev_tokens if tok in chunk_tokens) / len(ev_tokens)
        if token_coverage < min_token_coverage:
            continue

        matcher = SequenceMatcher(None, ev_norm, chunk_norm, autojunk=False)
        longest = matcher.find_longest_match(0, len(ev_norm), 0, len(chunk_norm))
        contiguous_ratio = longest.size / len(ev_norm)
        if contiguous_ratio >= min_contiguous_ratio:
            matched_ids.append(ev.evidence_id)

    return tuple(matched_ids)


class TfidfLexicalRetriever:
    """Unicode-aware character n-gram TF-IDF lexical retrieval baseline using scikit-learn."""

    def __init__(self, chunks: Sequence[TextChunk]) -> None:
        self.chunks = list(chunks)
        start = time.perf_counter()
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            sublinear_tf=True,
            norm="l2",
        )
        texts = [c.text for c in self.chunks]
        self._matrix = self.vectorizer.fit_transform(texts) if texts else None
        self.index_build_latency_ms = (time.perf_counter() - start) * 1000.0

    def search(self, query: str, *, top_k: int = 5) -> tuple[list[tuple[TextChunk, float]], float]:
        """Rank chunks by TF-IDF cosine similarity and return (results, search_latency_ms)."""
        start = time.perf_counter()
        if not self.chunks or self._matrix is None or not query.strip():
            return [], (time.perf_counter() - start) * 1000.0

        q_vec = self.vectorizer.transform([query])
        scores = (q_vec @ self._matrix.T).toarray().ravel()
        k = min(int(top_k), len(self.chunks))
        if k <= 0:
            return [], (time.perf_counter() - start) * 1000.0

        top_indices = np.argsort(scores)[::-1][:k]
        ranked = [(self.chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]
        latency_ms = (time.perf_counter() - start) * 1000.0
        return ranked, latency_ms


def compute_question_metrics(
    ranked_evidence_per_chunk: Sequence[Sequence[str]],
    relevant_evidence_ids: Sequence[str],
    *,
    mrr_max_depth: int = MRR_MAX_DEPTH,
) -> dict[str, Any]:
    """Compute deduplicated evidence-level Recall@1/3/5, Hit Rate@1/3/5, and MRR@depth."""
    relevant_set = set(relevant_evidence_ids)
    if not relevant_set:
        return {
            "recall_at_1": None,
            "recall_at_3": None,
            "recall_at_5": None,
            "hit_at_1": None,
            "hit_at_3": None,
            "hit_at_5": None,
            "mrr": None,
            "first_relevant_rank": None,
            "retrieved_relevant_evidence_ids": [],
        }

    matched_up_to_k: dict[int, set[str]] = {1: set(), 3: set(), 5: set()}
    first_relevant_rank: int | None = None

    for rank_idx, chunk_ev_ids in enumerate(ranked_evidence_per_chunk[:5], start=1):
        rel_in_chunk = [eid for eid in chunk_ev_ids if eid in relevant_set]
        if rel_in_chunk and first_relevant_rank is None and rank_idx <= mrr_max_depth:
            first_relevant_rank = rank_idx
        for k in TOP_K_VALUES:
            if rank_idx <= k:
                matched_up_to_k[k].update(rel_in_chunk)

    denom = len(relevant_set)
    mrr = (1.0 / first_relevant_rank) if first_relevant_rank is not None else 0.0

    return {
        "recall_at_1": len(matched_up_to_k[1]) / denom,
        "recall_at_3": len(matched_up_to_k[3]) / denom,
        "recall_at_5": len(matched_up_to_k[5]) / denom,
        "hit_at_1": 1.0 if matched_up_to_k[1] else 0.0,
        "hit_at_3": 1.0 if matched_up_to_k[3] else 0.0,
        "hit_at_5": 1.0 if matched_up_to_k[5] else 0.0,
        "mrr": mrr,
        "first_relevant_rank": first_relevant_rank,
        "retrieved_relevant_evidence_ids": sorted(matched_up_to_k[5]),
    }


def aggregate_positive_metrics(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute macro-averaged Recall@k, Hit Rate@k, MRR, and latencies over answerable questions."""
    pos_rows = [r for r in rows if r["answerable"]]
    if not pos_rows:
        return {
            "count": 0,
            "recall_at_1": 0.0,
            "recall_at_3": 0.0,
            "recall_at_5": 0.0,
            "hit_rate_at_1": 0.0,
            "hit_rate_at_3": 0.0,
            "hit_rate_at_5": 0.0,
            "mrr": 0.0,
            "mean_latency_ms": 0.0,
            "median_latency_ms": 0.0,
        }

    all_latencies = [float(r["total_latency_ms"]) for r in rows]
    return {
        "count": len(pos_rows),
        "recall_at_1": statistics.mean(float(r["recall_at_1"]) for r in pos_rows),
        "recall_at_3": statistics.mean(float(r["recall_at_3"]) for r in pos_rows),
        "recall_at_5": statistics.mean(float(r["recall_at_5"]) for r in pos_rows),
        "hit_rate_at_1": statistics.mean(float(r["hit_at_1"]) for r in pos_rows),
        "hit_rate_at_3": statistics.mean(float(r["hit_at_3"]) for r in pos_rows),
        "hit_rate_at_5": statistics.mean(float(r["hit_at_5"]) for r in pos_rows),
        "mrr": statistics.mean(float(r["mrr"]) for r in pos_rows),
        "mean_latency_ms": statistics.mean(all_latencies),
        "median_latency_ms": statistics.median(all_latencies),
    }


def compute_threshold_metrics(
    rows: Sequence[dict[str, Any]],
    thresholds: Sequence[float] = CANDIDATE_THRESHOLDS,
    *,
    split_name: str = "dev",
) -> list[dict[str, Any]]:
    """Evaluate threshold acceptance, OOS rejection, and threshold-filtered operational Recall@5."""
    pos_rows = [r for r in rows if r["answerable"]]
    oos_rows = [r for r in rows if not r["answerable"]]
    out: list[dict[str, Any]] = []

    for thr in thresholds:
        thr_f = float(thr)
        pos_accepted = sum(1 for r in pos_rows if float(r["top1_score"]) >= thr_f)
        oos_rejected = sum(1 for r in oos_rows if float(r["top1_score"]) < thr_f)

        pos_acc_rate = pos_accepted / len(pos_rows) if pos_rows else 0.0
        oos_rej_rate = oos_rejected / len(oos_rows) if oos_rows else 0.0

        op_recalls: list[float] = []
        for r in pos_rows:
            relevant_set = set(r["ground_truth_evidence_ids"])
            matched_above: set[str] = set()
            for score, ev_list in zip(r["top5_scores"], r["top5_chunk_evidence_ids"]):
                if float(score) >= thr_f:
                    matched_above.update(eid for eid in ev_list if eid in relevant_set)
            op_recalls.append(len(matched_above) / len(relevant_set))

        out.append(
            {
                "split": split_name,
                "threshold": thr_f,
                "answerable_count": len(pos_rows),
                "oos_count": len(oos_rows),
                "answerable_acceptance_rate": pos_acc_rate,
                "answerable_false_rejection_rate": 1.0 - pos_acc_rate,
                "oos_rejection_rate": oos_rej_rate,
                "oos_false_acceptance_rate": 1.0 - oos_rej_rate,
                "operational_recall_at_5": statistics.mean(op_recalls) if op_recalls else 0.0,
            }
        )
    return out


def select_chunking_configuration(dev_config_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically select winning chunking config on development metrics only."""
    if not dev_config_rows:
        raise ValueError("Danh sách kết quả development rỗng, không thể chọn cấu hình.")

    ranked = sorted(
        dev_config_rows,
        key=lambda row: (
            round(float(row["recall_at_5"]), 6),
            round(float(row["mrr"]), 6),
            round(float(row["recall_at_3"]), 6),
            -round(float(row["mean_latency_ms"]), 3),
            -int(row["num_chunks"]),
        ),
        reverse=True,
    )
    return dict(ranked[0])


def select_similarity_threshold(dev_threshold_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically select operational threshold using development set metrics only."""
    if not dev_threshold_rows:
        raise ValueError("Danh sách ngưỡng development rỗng.")

    eligible = [
        r for r in dev_threshold_rows if float(r["answerable_acceptance_rate"]) >= 0.85
    ]
    pool = eligible if eligible else list(dev_threshold_rows)

    ranked = sorted(
        pool,
        key=lambda r: (
            round(
                0.5 * float(r["answerable_acceptance_rate"])
                + 0.5 * float(r["oos_rejection_rate"]),
                6,
            ),
            round(float(r["operational_recall_at_5"]), 6),
            round(float(r["oos_rejection_rate"]), 6),
            -abs(float(r["threshold"]) - 0.35),
        ),
        reverse=True,
    )
    return dict(ranked[0])


def _evaluate_semantic_on_questions(
    questions: Sequence[BenchmarkQuestion],
    query_vectors: dict[str, np.ndarray],
    query_embed_latencies_ms: dict[str, float],
    store: FaissVectorStore,
    evidence_map: dict[str, EvidenceUnit],
    *,
    config_id: str,
    retriever_type: str = "semantic_faiss",
) -> list[dict[str, Any]]:
    """Run FAISS Top-5 search and collect per-question metrics using precomputed query vectors."""
    evidences_list = list(evidence_map.values())
    rows: list[dict[str, Any]] = []

    for q in questions:
        q_vec = query_vectors[q.question_id]
        t0 = time.perf_counter()
        matches = store.search(q_vec, top_k=5)
        search_ms = (time.perf_counter() - t0) * 1000.0
        embed_ms = query_embed_latencies_ms[q.question_id]

        top5_chunk_evs = [
            match_chunk_to_evidences(chunk, evidences_list) for chunk, _ in matches
        ]
        top5_scores = [float(score) for _, score in matches]
        q_metrics = compute_question_metrics(top5_chunk_evs, q.relevant_evidence_ids)

        rows.append(
            {
                "question_id": q.question_id,
                "split": q.split,
                "category": q.category,
                "language": q.language,
                "answerable": q.answerable,
                "config_id": config_id,
                "retriever_type": retriever_type,
                "question": q.question,
                "ground_truth_evidence_ids": list(q.relevant_evidence_ids),
                "top5_chunk_ids": [chunk.chunk_id for chunk, _ in matches],
                "top5_doc_names": [chunk.doc_name for chunk, _ in matches],
                "top5_locations": [chunk.source_location for chunk, _ in matches],
                "top5_scores": top5_scores,
                "top5_chunk_evidence_ids": [list(evs) for evs in top5_chunk_evs],
                "top1_score": top5_scores[0] if top5_scores else 0.0,
                "retrieved_relevant_evidence_ids": q_metrics["retrieved_relevant_evidence_ids"],
                "recall_at_1": q_metrics["recall_at_1"],
                "recall_at_3": q_metrics["recall_at_3"],
                "recall_at_5": q_metrics["recall_at_5"],
                "hit_at_1": q_metrics["hit_at_1"],
                "hit_at_3": q_metrics["hit_at_3"],
                "hit_at_5": q_metrics["hit_at_5"],
                "mrr": q_metrics["mrr"],
                "first_relevant_rank": q_metrics["first_relevant_rank"],
                "query_embed_latency_ms": embed_ms,
                "search_latency_ms": search_ms,
                "total_latency_ms": embed_ms + search_ms,
            }
        )
    return rows


def _evaluate_lexical_on_questions(
    questions: Sequence[BenchmarkQuestion],
    lexical_retriever: TfidfLexicalRetriever,
    evidence_map: dict[str, EvidenceUnit],
    *,
    config_id: str,
) -> list[dict[str, Any]]:
    """Run TF-IDF Top-5 search and collect per-question metrics on the same chunk corpus."""
    evidences_list = list(evidence_map.values())
    rows: list[dict[str, Any]] = []

    for q in questions:
        matches, search_ms = lexical_retriever.search(q.question, top_k=5)
        top5_chunk_evs = [
            match_chunk_to_evidences(chunk, evidences_list) for chunk, _ in matches
        ]
        top5_scores = [float(score) for _, score in matches]
        q_metrics = compute_question_metrics(top5_chunk_evs, q.relevant_evidence_ids)

        rows.append(
            {
                "question_id": q.question_id,
                "split": q.split,
                "category": q.category,
                "language": q.language,
                "answerable": q.answerable,
                "config_id": config_id,
                "retriever_type": "lexical_tfidf",
                "question": q.question,
                "ground_truth_evidence_ids": list(q.relevant_evidence_ids),
                "top5_chunk_ids": [chunk.chunk_id for chunk, _ in matches],
                "top5_doc_names": [chunk.doc_name for chunk, _ in matches],
                "top5_locations": [chunk.source_location for chunk, _ in matches],
                "top5_scores": top5_scores,
                "top5_chunk_evidence_ids": [list(evs) for evs in top5_chunk_evs],
                "top1_score": top5_scores[0] if top5_scores else 0.0,
                "retrieved_relevant_evidence_ids": q_metrics["retrieved_relevant_evidence_ids"],
                "recall_at_1": q_metrics["recall_at_1"],
                "recall_at_3": q_metrics["recall_at_3"],
                "recall_at_5": q_metrics["recall_at_5"],
                "hit_at_1": q_metrics["hit_at_1"],
                "hit_at_3": q_metrics["hit_at_3"],
                "hit_at_5": q_metrics["hit_at_5"],
                "mrr": q_metrics["mrr"],
                "first_relevant_rank": q_metrics["first_relevant_rank"],
                "query_embed_latency_ms": 0.0,
                "search_latency_ms": search_ms,
                "total_latency_ms": search_ms,
            }
        )
    return rows


def _base_layout(title: str, xaxis_title: str, yaxis_title: str) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 16, "color": _NAVY}},
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": {"family": "Arial, sans-serif", "color": _NAVY, "size": 12},
        "xaxis": {"title": xaxis_title, "gridcolor": _GRID, "linecolor": _GRID},
        "yaxis": {"title": yaxis_title, "gridcolor": _GRID, "linecolor": _GRID},
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1.0},
        "margin": {"t": 80, "l": 65, "r": 30, "b": 60},
    }


def build_evaluation_plots(
    config_df: pd.DataFrame,
    heldout_comparison: dict[str, dict[str, Any]],
    category_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
) -> dict[str, go.Figure]:
    """Create the 6 required Vietnamese Plotly evaluation charts."""
    figs: dict[str, go.Figure] = {}
    dev_df = config_df[
        (config_df["split"] == "dev")
        & (config_df["retriever_type"] == "semantic_faiss")
    ]

    # 1. Recall@1, Recall@3, Recall@5 across configurations (Dev)
    fig1 = go.Figure()
    for metric, label, color in (
        ("recall_at_1", "Recall@1", _BLUE_LIGHT),
        ("recall_at_3", "Recall@3", _BLUE),
        ("recall_at_5", "Recall@5", _NAVY),
    ):
        fig1.add_trace(
            go.Bar(
                name=label,
                x=dev_df["label"],
                y=dev_df[metric],
                text=[f"{v:.3f}" for v in dev_df[metric]],
                textposition="outside",
                marker_color=color,
            )
        )
    fig1.update_layout(
        **_base_layout(
            "So sánh Recall@1, Recall@3 và Recall@5 giữa các cấu hình (Tập Development)",
            "Cấu hình chunking (kích thước / chồng lấp)",
            "Điểm Recall (0–1)",
        ),
        barmode="group",
        yaxis_range=[0, 1.15],
    )
    figs["01_recall_comparison.html"] = fig1

    # 2. MRR comparison across configurations (Dev)
    fig2 = go.Figure(
        data=[
            go.Bar(
                name="MRR@5",
                x=dev_df["label"],
                y=dev_df["mrr"],
                text=[f"{v:.3f}" for v in dev_df["mrr"]],
                textposition="outside",
                marker_color=_BLUE,
            )
        ]
    )
    fig2.update_layout(
        **_base_layout(
            "So sánh Mean Reciprocal Rank (MRR@5) giữa các cấu hình chunking (Development)",
            "Cấu hình chunking",
            "MRR@5 (0–1)",
        ),
        yaxis_range=[0, 1.15],
    )
    figs["02_mrr_comparison.html"] = fig2

    # 3. Semantic (FAISS) vs Lexical (TF-IDF) on Held-out
    sem = heldout_comparison["semantic_faiss"]
    lex = heldout_comparison["lexical_tfidf"]
    metric_names = ["Recall@1", "Recall@3", "Recall@5", "MRR@5"]
    sem_vals = [sem["recall_at_1"], sem["recall_at_3"], sem["recall_at_5"], sem["mrr"]]
    lex_vals = [lex["recall_at_1"], lex["recall_at_3"], lex["recall_at_5"], lex["mrr"]]
    fig3 = go.Figure(
        data=[
            go.Bar(
                name="Truy xuất ngữ nghĩa (MiniLM + FAISS)",
                x=metric_names,
                y=sem_vals,
                text=[f"{v:.3f}" for v in sem_vals],
                textposition="outside",
                marker_color=_BLUE,
            ),
            go.Bar(
                name="Truy xuất từ khóa (TF-IDF char n-gram)",
                x=metric_names,
                y=lex_vals,
                text=[f"{v:.3f}" for v in lex_vals],
                textposition="outside",
                marker_color=_SLATE,
            ),
        ]
    )
    fig3.update_layout(
        **_base_layout(
            "So sánh Truy xuất ngữ nghĩa (FAISS) và Truy xuất từ khóa (TF-IDF) trên tập Held-out",
            "Chỉ số đánh giá",
            "Giá trị (0–1)",
        ),
        barmode="group",
        yaxis_range=[0, 1.15],
    )
    figs["03_semantic_vs_lexical.html"] = fig3

    # 4. Per-category retrieval performance (Held-out)
    cat_labels = {
        "direct_factual": "Hỏi trực tiếp",
        "paraphrased": "Diễn đạt lại",
        "cross_language": "Chéo ngôn ngữ",
        "multi_evidence": "Đa bằng chứng",
    }
    held_cat = category_df[category_df["split"] == "held_out"].copy()
    held_cat["category_vi"] = held_cat["category"].map(lambda c: cat_labels.get(c, c))
    sem_cat = held_cat[held_cat["retriever_type"] == "semantic_faiss"]
    lex_cat = held_cat[held_cat["retriever_type"] == "lexical_tfidf"]

    fig4 = go.Figure(
        data=[
            go.Bar(
                name="Ngữ nghĩa Recall@5",
                x=sem_cat["category_vi"],
                y=sem_cat["recall_at_5"],
                text=[f"{v:.3f}" for v in sem_cat["recall_at_5"]],
                textposition="outside",
                marker_color=_BLUE,
            ),
            go.Bar(
                name="Ngữ nghĩa MRR@5",
                x=sem_cat["category_vi"],
                y=sem_cat["mrr"],
                text=[f"{v:.3f}" for v in sem_cat["mrr"]],
                textposition="outside",
                marker_color=_NAVY,
            ),
            go.Bar(
                name="TF-IDF Recall@5",
                x=lex_cat["category_vi"],
                y=lex_cat["recall_at_5"],
                text=[f"{v:.3f}" for v in lex_cat["recall_at_5"]],
                textposition="outside",
                marker_color=_SLATE,
            ),
        ]
    )
    fig4.update_layout(
        **_base_layout(
            "Hiệu quả truy xuất theo nhóm câu hỏi trên tập Held-out",
            "Nhóm câu hỏi",
            "Giá trị (0–1)",
        ),
        barmode="group",
        yaxis_range=[0, 1.18],
    )
    figs["04_category_performance.html"] = fig4

    # 5. Similarity threshold impact (Held-out semantic)
    held_thr = threshold_df[threshold_df["split"] == "held_out"].sort_values("threshold")
    fig5 = go.Figure()
    for col, name, color in (
        ("answerable_acceptance_rate", "Tỷ lệ chấp nhận câu hỏi trả lời được", _BLUE),
        ("oos_rejection_rate", "Tỷ lệ từ chối câu hỏi ngoài phạm vi", _TEAL),
        ("operational_recall_at_5", "Operational Recall@5 (sau lọc ngưỡng)", _AMBER),
    ):
        fig5.add_trace(
            go.Scatter(
                name=name,
                x=held_thr["threshold"],
                y=held_thr[col],
                mode="lines+markers+text",
                text=[f"{v:.2f}" for v in held_thr[col]],
                textposition="top center",
                line={"color": color, "width": 2.5},
            )
        )
    fig5.update_layout(
        **_base_layout(
            "Ảnh hưởng của ngưỡng tương đồng đến độ chấp nhận và từ chối ngoài phạm vi (Held-out)",
            "Ngưỡng cosine similarity",
            "Tỷ lệ / Điểm (0–1)",
        ),
        yaxis_range=[0, 1.15],
    )
    figs["05_threshold_analysis.html"] = fig5

    # 6. Query latency comparison
    lat_labels = list(dev_df["label"]) + ["Held-out: Ngữ nghĩa (FAISS)", "Held-out: Từ khóa (TF-IDF)"]
    lat_mean = list(dev_df["mean_latency_ms"]) + [sem["mean_latency_ms"], lex["mean_latency_ms"]]
    lat_med = list(dev_df["median_latency_ms"]) + [sem["median_latency_ms"], lex["median_latency_ms"]]
    fig6 = go.Figure(
        data=[
            go.Bar(
                name="Độ trễ trung bình (ms)",
                x=lat_labels,
                y=lat_mean,
                text=[f"{v:.2f}" for v in lat_mean],
                textposition="outside",
                marker_color=_BLUE,
            ),
            go.Bar(
                name="Độ trễ trung vị (ms)",
                x=lat_labels,
                y=lat_med,
                text=[f"{v:.2f}" for v in lat_med],
                textposition="outside",
                marker_color=_NAVY,
            ),
        ]
    )
    fig6.update_layout(
        **_base_layout(
            "Độ trễ truy xuất trung bình và trung vị (embedding + tìm kiếm)",
            "Cấu hình / Phương pháp",
            "Thời gian (ms)",
        ),
        barmode="group",
    )
    figs["06_query_latency.html"] = fig6

    return figs


def save_evaluation_plots(figs: dict[str, go.Figure], plots_dir: Path) -> list[Path]:
    """Save Plotly figures as standalone UTF-8 HTML files."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for filename, fig in figs.items():
        out_path = plots_dir / filename
        out_path.write_text(
            fig.to_html(include_plotlyjs="cdn", full_html=True),
            encoding="utf-8",
        )
        saved.append(out_path)
    return saved


def _flatten_result_row(row: dict[str, Any]) -> dict[str, Any]:
    """Serialize list fields cleanly for UTF-8 CSV output."""
    return {
        "question_id": row["question_id"],
        "split": row["split"],
        "category": row["category"],
        "language": row["language"],
        "answerable": row["answerable"],
        "config_id": row["config_id"],
        "retriever_type": row["retriever_type"],
        "question": row["question"],
        "ground_truth_evidence_ids": ";".join(row["ground_truth_evidence_ids"]),
        "retrieved_relevant_evidence_ids": ";".join(row["retrieved_relevant_evidence_ids"]),
        "top5_chunk_ids": ";".join(row["top5_chunk_ids"]),
        "top5_doc_names": ";".join(row["top5_doc_names"]),
        "top5_locations": ";".join(row["top5_locations"]),
        "top5_scores": ";".join(f"{s:.4f}" for s in row["top5_scores"]),
        "top1_score": round(float(row["top1_score"]), 4),
        "recall_at_1": "" if row["recall_at_1"] is None else round(float(row["recall_at_1"]), 4),
        "recall_at_3": "" if row["recall_at_3"] is None else round(float(row["recall_at_3"]), 4),
        "recall_at_5": "" if row["recall_at_5"] is None else round(float(row["recall_at_5"]), 4),
        "hit_at_1": "" if row["hit_at_1"] is None else round(float(row["hit_at_1"]), 4),
        "hit_at_3": "" if row["hit_at_3"] is None else round(float(row["hit_at_3"]), 4),
        "hit_at_5": "" if row["hit_at_5"] is None else round(float(row["hit_at_5"]), 4),
        "mrr": "" if row["mrr"] is None else round(float(row["mrr"]), 4),
        "first_relevant_rank": "" if row["first_relevant_rank"] is None else int(row["first_relevant_rank"]),
        "query_embed_latency_ms": round(float(row["query_embed_latency_ms"]), 3),
        "search_latency_ms": round(float(row["search_latency_ms"]), 3),
        "total_latency_ms": round(float(row["total_latency_ms"]), 3),
    }


def run_evaluation_pipeline(
    config: AppConfig | None = None,
    *,
    embedding_service: EmbeddingService | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 4 benchmark evaluation and save all CSV/JSON/plot outputs."""
    cfg = config if config is not None else load_config()
    sample_dir = cfg.paths.sample_documents_dir
    eval_dir = cfg.paths.evaluation_dir
    outputs_dir = cfg.paths.outputs_dir
    plots_dir = cfg.paths.plots_dir

    outputs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    documents = load_sample_documents(sample_dir)
    evidence_map = load_evidence_annotations(eval_dir / "evidence_annotations.json")
    questions = load_benchmark_questions(eval_dir / "benchmark_questions.json")
    verify_annotations_against_documents(documents, evidence_map)

    dev_questions = [q for q in questions if q.split == "dev"]
    heldout_questions = [q for q in questions if q.split == "held_out"]

    emb = (
        embedding_service
        if embedding_service is not None
        else EmbeddingService.from_config(cfg.embeddings, local_files_only=True)
    )

    # Warm up CPU model before measuring per-query embedding latency.
    _ = emb.embed_query("Khởi động mô hình embedding tiếng Việt.")

    query_vectors: dict[str, np.ndarray] = {}
    query_embed_latencies_ms: dict[str, float] = {}
    for q in questions:
        t0 = time.perf_counter()
        query_vectors[q.question_id] = emb.embed_query(q.question)
        query_embed_latencies_ms[q.question_id] = (time.perf_counter() - t0) * 1000.0

    # 1. Compare all 4 chunking configurations on Development split ONLY.
    config_artifacts: dict[str, dict[str, Any]] = {}
    config_comparison_rows: list[dict[str, Any]] = []
    dev_threshold_rows_by_cfg: dict[str, list[dict[str, Any]]] = {}

    for cspec in CHUNKING_CONFIGS:
        cid = cspec["config_id"]
        csize = int(cspec["chunk_size"])
        coverlap = int(cspec["chunk_overlap"])

        splitter = TokenizerTextSplitter(
            emb.tokenizer,
            max_seq_length=emb.max_seq_length,
            chunk_size=csize,
            chunk_overlap=coverlap,
        )
        chunks = splitter.split_documents(documents)
        max_chunk_tokens = max(c.token_count for c in chunks)
        if max_chunk_tokens > emb.max_seq_length:
            raise ValueError(
                f"Cấu hình {cid} có chunk vượt giới hạn {emb.max_seq_length} token ({max_chunk_tokens})."
            )

        t_emb0 = time.perf_counter()
        doc_vectors = emb.embed_texts([c.text for c in chunks], batch_size=cfg.embeddings.batch_size)
        doc_embed_ms = (time.perf_counter() - t_emb0) * 1000.0

        t_idx0 = time.perf_counter()
        store = FaissVectorStore(dimension=emb.dimension)
        store.add_chunks(chunks, doc_vectors)
        index_build_ms = (time.perf_counter() - t_idx0) * 1000.0

        dev_rows = _evaluate_semantic_on_questions(
            dev_questions,
            query_vectors,
            query_embed_latencies_ms,
            store,
            evidence_map,
            config_id=cid,
        )
        dev_agg = aggregate_positive_metrics(dev_rows)
        dev_thr_rows = compute_threshold_metrics(dev_rows, CANDIDATE_THRESHOLDS, split_name="dev")
        dev_threshold_rows_by_cfg[cid] = dev_thr_rows

        # Also evaluate TF-IDF baseline on Dev for completeness (never used to peek at held-out).
        lex_dev = TfidfLexicalRetriever(chunks)
        lex_dev_rows = _evaluate_lexical_on_questions(
            dev_questions, lex_dev, evidence_map, config_id=cid
        )
        lex_dev_agg = aggregate_positive_metrics(lex_dev_rows)

        config_comparison_rows.append(
            {
                "config_id": cid,
                "label": f"{cid} ({csize}/{coverlap})",
                "split": "dev",
                "retriever_type": "semantic_faiss",
                "chunk_size": csize,
                "chunk_overlap": coverlap,
                "num_chunks": len(chunks),
                "max_chunk_tokens": max_chunk_tokens,
                "doc_embed_time_ms": round(doc_embed_ms, 2),
                "index_build_time_ms": round(index_build_ms, 2),
                **dev_agg,
            }
        )
        config_comparison_rows.append(
            {
                "config_id": cid,
                "label": f"{cid} ({csize}/{coverlap})",
                "split": "dev",
                "retriever_type": "lexical_tfidf",
                "chunk_size": csize,
                "chunk_overlap": coverlap,
                "num_chunks": len(chunks),
                "max_chunk_tokens": max_chunk_tokens,
                "doc_embed_time_ms": 0.0,
                "index_build_time_ms": round(lex_dev.index_build_latency_ms, 2),
                **lex_dev_agg,
            }
        )

        config_artifacts[cid] = {
            "cspec": cspec,
            "chunks": chunks,
            "max_chunk_tokens": max_chunk_tokens,
            "store": store,
            "dev_rows": dev_rows,
            "lex_dev_rows": lex_dev_rows,
        }

    # 2. Freeze configuration & threshold strictly from Development results.
    dev_semantic_only = [
        r for r in config_comparison_rows if r["split"] == "dev" and r["retriever_type"] == "semantic_faiss"
    ]
    selected_cfg_row = select_chunking_configuration(dev_semantic_only)
    selected_id = selected_cfg_row["config_id"]
    selected_dev_thr_rows = dev_threshold_rows_by_cfg[selected_id]
    selected_thr_row = select_similarity_threshold(selected_dev_thr_rows)
    selected_threshold = float(selected_thr_row["threshold"])

    selected_config_payload = {
        "selected_config_id": selected_id,
        "chunk_size": int(selected_cfg_row["chunk_size"]),
        "chunk_overlap": int(selected_cfg_row["chunk_overlap"]),
        "num_chunks": int(selected_cfg_row["num_chunks"]),
        "max_chunk_tokens": int(selected_cfg_row["max_chunk_tokens"]),
        "top_k": 5,
        "similarity_threshold": selected_threshold,
        "selection_split": "dev",
        "selection_rationale": (
            f"Chọn {selected_id} (chunk_size={selected_cfg_row['chunk_size']}, "
            f"chunk_overlap={selected_cfg_row['chunk_overlap']}) dựa trên tập development theo thứ tự ưu tiên: "
            f"Recall@5={selected_cfg_row['recall_at_5']:.4f}, MRR@5={selected_cfg_row['mrr']:.4f}, "
            f"Recall@3={selected_cfg_row['recall_at_3']:.4f}, độ trễ trung bình={selected_cfg_row['mean_latency_ms']:.2f} ms. "
            f"Ngưỡng tương đồng {selected_threshold:.2f} được chọn từ dev với tỷ lệ chấp nhận câu trả lời được "
            f"{selected_thr_row['answerable_acceptance_rate']:.2%} và tỷ lệ từ chối ngoài phạm vi "
            f"{selected_thr_row['oos_rejection_rate']:.2%}."
        ),
        "dev_metrics": {
            "recall_at_1": selected_cfg_row["recall_at_1"],
            "recall_at_3": selected_cfg_row["recall_at_3"],
            "recall_at_5": selected_cfg_row["recall_at_5"],
            "mrr": selected_cfg_row["mrr"],
            "mean_latency_ms": selected_cfg_row["mean_latency_ms"],
            "median_latency_ms": selected_cfg_row["median_latency_ms"],
            "answerable_acceptance_rate": selected_thr_row["answerable_acceptance_rate"],
            "oos_rejection_rate": selected_thr_row["oos_rejection_rate"],
        },
    }
    (outputs_dir / "selected_config.json").write_text(
        json.dumps(selected_config_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 3. Evaluate frozen Semantic & TF-IDF Baseline on Held-out set ONCE.
    winning_art = config_artifacts[selected_id]
    winning_chunks: list[TextChunk] = winning_art["chunks"]
    winning_store: FaissVectorStore = winning_art["store"]
    winning_lex = TfidfLexicalRetriever(winning_chunks)

    heldout_sem_rows = _evaluate_semantic_on_questions(
        heldout_questions,
        query_vectors,
        query_embed_latencies_ms,
        winning_store,
        evidence_map,
        config_id=selected_id,
        retriever_type="semantic_faiss",
    )
    heldout_lex_rows = _evaluate_lexical_on_questions(
        heldout_questions,
        winning_lex,
        evidence_map,
        config_id=selected_id,
    )

    heldout_sem_agg = aggregate_positive_metrics(heldout_sem_rows)
    heldout_lex_agg = aggregate_positive_metrics(heldout_lex_rows)
    heldout_thr_rows = compute_threshold_metrics(
        heldout_sem_rows, CANDIDATE_THRESHOLDS, split_name="held_out"
    )
    heldout_selected_thr = next(
        r for r in heldout_thr_rows if abs(float(r["threshold"]) - selected_threshold) < 1e-9
    )

    # Category metrics across splits & retrievers for winning config
    category_rows: list[dict[str, Any]] = []
    for split_name, retriever_type, src_rows in (
        ("dev", "semantic_faiss", winning_art["dev_rows"]),
        ("dev", "lexical_tfidf", winning_art["lex_dev_rows"]),
        ("held_out", "semantic_faiss", heldout_sem_rows),
        ("held_out", "lexical_tfidf", heldout_lex_rows),
    ):
        for cat in ("direct_factual", "paraphrased", "cross_language", "multi_evidence"):
            cat_subset = [r for r in src_rows if r["category"] == cat]
            if not cat_subset:
                continue
            agg = aggregate_positive_metrics(cat_subset)
            category_rows.append(
                {
                    "split": split_name,
                    "config_id": selected_id,
                    "retriever_type": retriever_type,
                    "category": cat,
                    **agg,
                }
            )

    # Save CSV artifacts
    all_eval_rows = (
        winning_art["dev_rows"]
        + winning_art["lex_dev_rows"]
        + heldout_sem_rows
        + heldout_lex_rows
    )
    eval_df = pd.DataFrame([_flatten_result_row(r) for r in all_eval_rows])
    eval_df.to_csv(outputs_dir / "evaluation_results.csv", index=False, encoding="utf-8")

    config_df = pd.DataFrame(config_comparison_rows)
    config_df.to_csv(outputs_dir / "configuration_comparison.csv", index=False, encoding="utf-8")

    category_df = pd.DataFrame(category_rows)
    category_df.to_csv(outputs_dir / "category_metrics.csv", index=False, encoding="utf-8")

    threshold_df = pd.DataFrame(selected_dev_thr_rows + heldout_thr_rows)
    threshold_df.to_csv(outputs_dir / "threshold_analysis.csv", index=False, encoding="utf-8")

    # Build and save 6 Plotly charts
    heldout_comparison = {
        "semantic_faiss": heldout_sem_agg,
        "lexical_tfidf": heldout_lex_agg,
    }
    figs = build_evaluation_plots(config_df, heldout_comparison, category_df, threshold_df)
    saved_plots = save_evaluation_plots(figs, plots_dir)

    summary_payload = {
        "benchmark_metadata": {
            "num_documents": len(documents),
            "document_names": [d.name for d in documents],
            "num_evidence_units": len(evidence_map),
            "total_questions": len(questions),
            "dev_questions": len(dev_questions),
            "held_out_questions": len(heldout_questions),
            "answerable_questions": sum(1 for q in questions if q.answerable),
            "out_of_scope_questions": sum(1 for q in questions if not q.answerable),
            "mrr_max_depth": MRR_MAX_DEPTH,
            "embedding_model": emb.model_name,
            "embedding_dimension": emb.dimension,
            "max_seq_length": emb.max_seq_length,
            "latency_methodology": (
                "Mô hình MiniLM được warm-up trước khi đo; query_embed_latency_ms đo 1 lần "
                "không cache cho mỗi câu hỏi, search_latency_ms đo riêng cho từng cấu hình FAISS/TF-IDF, "
                "và total_latency_ms là tổng hai thành phần."
            ),
        },
        "selected_configuration": selected_config_payload,
        "held_out_results": {
            "semantic_faiss": {
                **heldout_sem_agg,
                "num_chunks": len(winning_chunks),
                "threshold": selected_threshold,
                "answerable_acceptance_rate": heldout_selected_thr["answerable_acceptance_rate"],
                "answerable_false_rejection_rate": heldout_selected_thr["answerable_false_rejection_rate"],
                "oos_rejection_rate": heldout_selected_thr["oos_rejection_rate"],
                "oos_false_acceptance_rate": heldout_selected_thr["oos_false_acceptance_rate"],
                "operational_recall_at_5": heldout_selected_thr["operational_recall_at_5"],
            },
            "lexical_tfidf": {
                **heldout_lex_agg,
                "num_chunks": len(winning_chunks),
                "index_build_time_ms": round(winning_lex.index_build_latency_ms, 2),
            },
        },
        "outputs": {
            "evaluation_results_csv": "outputs/evaluation_results.csv",
            "evaluation_summary_json": "outputs/evaluation_summary.json",
            "configuration_comparison_csv": "outputs/configuration_comparison.csv",
            "category_metrics_csv": "outputs/category_metrics.csv",
            "threshold_analysis_csv": "outputs/threshold_analysis.csv",
            "selected_config_json": "outputs/selected_config.json",
            "plots": [f"outputs/plots/{p.name}" for p in saved_plots],
        },
        "limitations": [
            "Bộ benchmark gồm 6 tài liệu giả lập và 60 câu hỏi tổng hợp, không đại diện đầy đủ cho dữ liệu thực tế quy mô lớn.",
            "Recall@k và MRR chỉ đo chất lượng truy xuất đoạn văn bản, không đồng nghĩa với độ chính xác câu trả lời của Gemini.",
            "Ngưỡng cosine similarity đơn lẻ không thể nhận diện chắc chắn mọi câu hỏi ngoài phạm vi khi câu hỏi chứa từ khóa gần miền tài liệu.",
        ],
    }
    (outputs_dir / "evaluation_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return summary_payload

"""Evaluation artifact loader and Vietnamese Plotly chart builders."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_NAVY = "#0F172A"
_BLUE = "#2563EB"
_BLUE_LIGHT = "#60A5FA"
_SLATE = "#64748B"
_TEAL = "#0D9488"
_AMBER = "#D97706"
_GRID = "#E2E8F0"

CATEGORY_LABELS_VI: dict[str, str] = {
    "direct_factual": "Hỏi trực tiếp",
    "paraphrased": "Diễn đạt lại",
    "cross_language": "Chéo ngôn ngữ",
    "multi_evidence": "Đa bằng chứng",
    "out_of_scope": "Ngoài phạm vi",
}


@st.cache_data(ttl="5m", max_entries=4)
def load_evaluation_artifacts(outputs_dir_str: str) -> dict[str, Any]:
    """Load precomputed Phase 4 evaluation CSV/JSON artifacts without rerunning evaluate.py."""
    outputs_dir = Path(outputs_dir_str)
    required_files = (
        "evaluation_summary.json",
        "selected_config.json",
        "evaluation_results.csv",
        "configuration_comparison.csv",
        "category_metrics.csv",
        "threshold_analysis.csv",
    )
    missing = [name for name in required_files if not (outputs_dir / name).is_file()]
    if missing:
        return {
            "available": False,
            "missing_files": missing,
            "error": (
                "Chưa tìm thấy đầy đủ tệp kết quả đánh giá trong thư mục outputs/. "
                f"Các tệp còn thiếu: {', '.join(missing)}."
            ),
        }

    try:
        summary = json.loads((outputs_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
        selected_config = json.loads((outputs_dir / "selected_config.json").read_text(encoding="utf-8"))
        results_df = pd.read_csv(outputs_dir / "evaluation_results.csv")
        config_df = pd.read_csv(outputs_dir / "configuration_comparison.csv")
        category_df = pd.read_csv(outputs_dir / "category_metrics.csv")
        threshold_df = pd.read_csv(outputs_dir / "threshold_analysis.csv")
    except Exception:
        return {
            "available": False,
            "missing_files": [],
            "error": (
                "Không thể đọc tệp kết quả đánh giá (JSON/CSV bị hỏng hoặc sai định dạng). "
                "Vui lòng chạy lại evaluate.py để tái tạo dữ liệu."
            ),
        }

    if (
        "held_out_results" not in summary
        or "benchmark_metadata" not in summary
        or results_df.empty
        or config_df.empty
    ):
        return {
            "available": False,
            "missing_files": [],
            "error": "Dữ liệu đánh giá chưa đầy đủ hoặc không đồng nhất. Vui lòng chạy lại evaluate.py.",
        }

    return {
        "available": True,
        "summary": summary,
        "selected_config": selected_config,
        "results_df": results_df,
        "config_df": config_df,
        "category_df": category_df,
        "threshold_df": threshold_df,
    }


def _layout_base(title: str, xaxis_title: str, yaxis_title: str, height: int = 400) -> dict[str, Any]:
    return {
        "title": {"text": title, "font": {"size": 14, "color": _NAVY}, "x": 0.0, "xanchor": "left"},
        "paper_bgcolor": "#FFFFFF",
        "plot_bgcolor": "#FFFFFF",
        "font": {"family": "sans-serif", "color": _NAVY, "size": 12},
        "xaxis": {"title": xaxis_title, "gridcolor": _GRID, "linecolor": _GRID},
        "yaxis": {"title": yaxis_title, "gridcolor": _GRID, "linecolor": _GRID},
        "legend": {
            "orientation": "h",
            "yanchor": "top",
            "y": -0.25,
            "xanchor": "center",
            "x": 0.5,
        },
        "margin": {"t": 54, "l": 56, "r": 24, "b": 92},
        "height": height,
    }


def build_explorer_similarity_chart(
    results: list[Any],
    threshold: float,
) -> go.Figure:
    """Create a horizontal Plotly bar chart of retrieved cosine similarity scores."""
    ordered = list(reversed(results))
    labels = [f"#{r.rank} · {r.doc_name} ({r.source_location})" for r in ordered]
    scores = [float(r.similarity) for r in ordered]

    fig = go.Figure(
        data=[
            go.Bar(
                y=labels,
                x=scores,
                orientation="h",
                marker_color=_BLUE,
                text=[f"{s:.4f}" for s in scores],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Cosine similarity: %{x:.4f}<extra></extra>",
                name="Độ tương đồng cosine",
            )
        ]
    )
    fig.add_vline(
        x=threshold,
        line_dash="dash",
        line_color=_AMBER,
    )
    fig.add_annotation(
        x=threshold,
        y=1.05,
        yref="paper",
        yanchor="bottom",
        xanchor="center",
        text=f"Ngưỡng ({threshold:.2f})",
        showarrow=False,
        font={"color": _NAVY, "size": 11},
        bgcolor="rgba(255,255,255,0.95)",
        bordercolor=_AMBER,
        borderwidth=1,
        borderpad=3,
    )
    layout = _layout_base(
        "Điểm tương đồng cosine của các đoạn văn bản truy xuất được",
        "Cosine similarity (0–1)",
        "Thứ hạng và nguồn tài liệu",
        height=max(280, 95 + 48 * len(results)),
    )
    layout["margin"] = {"t": 78, "l": 56, "r": 24, "b": 56}
    fig.update_layout(
        **layout,
        xaxis_range=[0, 1.15],
        showlegend=False,
    )
    fig.update_yaxes(automargin=True)
    return fig


def build_benchmark_category_chart(results_df: pd.DataFrame) -> go.Figure:
    """Build question category distribution across Development and Held-out splits."""
    unique_q = results_df[results_df["retriever_type"] == "semantic_faiss"].drop_duplicates(
        subset=["question_id"]
    )
    categories = ["direct_factual", "paraphrased", "cross_language", "multi_evidence", "out_of_scope"]
    cat_names = [CATEGORY_LABELS_VI[c] for c in categories]
    dev_counts = [
        int(((unique_q["split"] == "dev") & (unique_q["category"] == c)).sum())
        for c in categories
    ]
    held_counts = [
        int(((unique_q["split"] == "held_out") & (unique_q["category"] == c)).sum())
        for c in categories
    ]

    fig = go.Figure(
        data=[
            go.Bar(name="Development (20)", x=cat_names, y=dev_counts, marker_color=_BLUE_LIGHT, text=dev_counts, textposition="outside"),
            go.Bar(name="Held-out (40)", x=cat_names, y=held_counts, marker_color=_BLUE, text=held_counts, textposition="outside"),
        ]
    )
    fig.update_layout(
        **_layout_base(
            "Phân bố nhóm câu hỏi giữa tập Development và Held-out",
            "Nhóm câu hỏi",
            "Số lượng câu hỏi",
            height=350,
        ),
        barmode="group",
        yaxis_range=[0, max(held_counts + [1]) + 3],
    )
    return fig


def build_semantic_vs_lexical_chart(summary: dict[str, Any]) -> go.Figure:
    """Compare Semantic (MiniLM + FAISS) and Lexical (TF-IDF) on Held-out metrics."""
    sem = summary["held_out_results"]["semantic_faiss"]
    lex = summary["held_out_results"]["lexical_tfidf"]
    metrics = ["Recall@1", "Recall@3", "Recall@5", "MRR@5"]
    sem_vals = [sem["recall_at_1"], sem["recall_at_3"], sem["recall_at_5"], sem["mrr"]]
    lex_vals = [lex["recall_at_1"], lex["recall_at_3"], lex["recall_at_5"], lex["mrr"]]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Truy xuất ngữ nghĩa (MiniLM + FAISS)",
                x=metrics,
                y=sem_vals,
                marker_color=_BLUE,
                text=[f"{v:.3f}" for v in sem_vals],
                textposition="outside",
            ),
            go.Bar(
                name="Truy xuất từ khóa (TF-IDF)",
                x=metrics,
                y=lex_vals,
                marker_color=_SLATE,
                text=[f"{v:.3f}" for v in lex_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        **_layout_base(
            "So sánh hiệu quả truy xuất trên tập Held-out",
            "Chỉ số đánh giá",
            "Giá trị (0–1)",
        ),
        barmode="group",
        yaxis_range=[0, 1.15],
    )
    return fig


def build_category_comparison_chart(category_df: pd.DataFrame) -> go.Figure:
    """Compare Semantic vs TF-IDF Recall@5 across held-out question categories."""
    compact_labels = {
        "direct_factual": "Hỏi<br>trực tiếp",
        "paraphrased": "Diễn đạt<br>lại",
        "cross_language": "Chéo<br>ngôn ngữ",
        "multi_evidence": "Đa bằng<br>chứng",
    }
    held = category_df[category_df["split"] == "held_out"].copy()
    held["category_vi"] = held["category"].map(
        lambda c: compact_labels.get(c, CATEGORY_LABELS_VI.get(c, c))
    )
    sem = held[held["retriever_type"] == "semantic_faiss"]
    lex = held[held["retriever_type"] == "lexical_tfidf"]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Ngữ nghĩa · Recall@5",
                x=sem["category_vi"],
                y=sem["recall_at_5"],
                marker_color=_BLUE,
                text=[f"{v:.2f}" for v in sem["recall_at_5"]],
                textposition="outside",
            ),
            go.Bar(
                name="Ngữ nghĩa · MRR@5",
                x=sem["category_vi"],
                y=sem["mrr"],
                marker_color=_NAVY,
                text=[f"{v:.2f}" for v in sem["mrr"]],
                textposition="outside",
            ),
            go.Bar(
                name="TF-IDF · Recall@5",
                x=lex["category_vi"],
                y=lex["recall_at_5"],
                marker_color=_SLATE,
                text=[f"{v:.2f}" for v in lex["recall_at_5"]],
                textposition="outside",
            ),
        ]
    )
    layout = _layout_base(
        "Hiệu quả truy xuất theo từng nhóm câu hỏi (Held-out)",
        "Nhóm câu hỏi",
        "Giá trị (0–1)",
        height=430,
    )
    layout["margin"] = {"t": 54, "l": 56, "r": 24, "b": 116}
    layout["legend"] = {
        "orientation": "h",
        "yanchor": "top",
        "y": -0.34,
        "xanchor": "center",
        "x": 0.5,
    }
    fig.update_layout(
        **layout,
        barmode="group",
        yaxis_range=[0, 1.18],
    )
    fig.update_xaxes(tickangle=0, title_standoff=12)
    return fig


def build_dev_config_chart(config_df: pd.DataFrame) -> go.Figure:
    """Plot Recall@1, Recall@3, Recall@5, and MRR@5 across Dev chunking configurations."""
    dev_sem = config_df[
        (config_df["split"] == "dev") & (config_df["retriever_type"] == "semantic_faiss")
    ]
    fig = go.Figure()
    for col, label, color in (
        ("recall_at_1", "Recall@1", _BLUE_LIGHT),
        ("recall_at_3", "Recall@3", _BLUE),
        ("recall_at_5", "Recall@5", _NAVY),
        ("mrr", "MRR@5", _TEAL),
    ):
        fig.add_trace(
            go.Bar(
                name=label,
                x=dev_sem["label"],
                y=dev_sem[col],
                marker_color=color,
                text=[f"{v:.3f}" for v in dev_sem[col]],
                textposition="outside",
            )
        )
    fig.update_layout(
        **_layout_base(
            "So sánh các cấu hình chunking trên tập Development",
            "Cấu hình (chunk_size / overlap)",
            "Giá trị (0–1)",
        ),
        barmode="group",
        yaxis_range=[0, 1.15],
    )
    return fig


def build_threshold_tradeoff_chart(threshold_df: pd.DataFrame) -> go.Figure:
    """Plot answerable acceptance vs OOS rejection across thresholds on Held-out."""
    held = threshold_df[threshold_df["split"] == "held_out"].sort_values("threshold")
    fig = go.Figure()
    for col, label, color, pos in (
        ("answerable_acceptance_rate", "Chấp nhận câu trả lời được", _BLUE, "top center"),
        ("oos_rejection_rate", "Từ chối câu hỏi ngoài phạm vi", _TEAL, "top center"),
        ("operational_recall_at_5", "Operational Recall@5", _AMBER, "bottom center"),
    ):
        fig.add_trace(
            go.Scatter(
                name=label,
                x=held["threshold"],
                y=held[col],
                mode="lines+markers+text",
                text=[f"{v:.2f}" for v in held[col]],
                textposition=pos,
                line={"color": color, "width": 2.5},
            )
        )
    fig.update_layout(
        **_layout_base(
            "Đánh đổi theo ngưỡng tương đồng cosine trên tập Held-out",
            "Ngưỡng cosine similarity",
            "Tỷ lệ / Chỉ số (0–1)",
        ),
        yaxis_range=[-0.05, 1.18],
    )
    return fig

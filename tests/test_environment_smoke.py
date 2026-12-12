"""Phase 1 environment, configuration, and embedding smoke tests."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import faiss
import numpy as np
import pytest
from sentence_transformers import SentenceTransformer

from src.config import NAV_ITEMS, PROJECT_ROOT, GeminiConfig, load_config


def test_python_version_is_3_12() -> None:
    """Verify the active interpreter is Python 3.12."""
    assert sys.version_info[:2] == (3, 12)


@pytest.mark.parametrize(
    "module_name",
    [
        "sentence_transformers",
        "faiss",
        "pymupdf",
        "docx",
        "streamlit",
        "google.genai",
        "numpy",
        "pandas",
        "plotly",
        "sklearn",
        "dotenv",
    ],
)
def test_required_packages_importable(module_name: str) -> None:
    """Verify all Phase 1 core dependencies import cleanly."""
    module = importlib.import_module(module_name)
    assert module is not None


def test_config_defaults_and_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify load_config resolves paths cleanly and handles missing .env."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    cfg = load_config(env_path=tmp_path / "nonexistent.env")

    assert cfg.paths.project_root == PROJECT_ROOT
    assert cfg.paths.sample_documents_dir.is_dir()
    assert cfg.paths.evaluation_dir.is_dir()
    assert cfg.paths.plots_dir.is_dir()
    assert cfg.embeddings.device == "cpu"
    assert cfg.documents.chunk_size_tokens < cfg.embeddings.max_seq_length
    assert not cfg.gemini.is_configured


def test_gemini_config_masks_api_key_in_repr() -> None:
    """Ensure GeminiConfig never exposes configured credentials in repr()."""
    secret_sample = "placeholder-secret-value-not-real"
    cfg = GeminiConfig(api_key=secret_sample, model="gemini-test")
    assert cfg.is_configured
    rendered = repr(cfg)
    assert secret_sample not in rendered
    assert "***" in rendered


def test_vietnamese_utf8_navigation_preserved() -> None:
    """Verify required Vietnamese navigation labels preserve diacritics."""
    assert NAV_ITEMS == (
        "Thư viện tài liệu",
        "Hỏi đáp AI",
        "Truy xuất ngữ nghĩa",
        "Đánh giá hệ thống",
    )
    for label in NAV_ITEMS:
        assert label.encode("utf-8").decode("utf-8") == label


def test_multilingual_embedding_and_faiss_cpu_smoke() -> None:
    """Verify local CPU embedding model and FAISS IndexFlatIP semantic ranking."""
    cfg = load_config()
    model = SentenceTransformer(cfg.embeddings.model_name, device=cfg.embeddings.device)

    assert model.max_seq_length == cfg.embeddings.max_seq_length
    assert model.get_embedding_dimension() == cfg.embeddings.embedding_dimension

    corpus = [
        "Quy định sử dụng thư viện và mượn trả giáo trình.",
        "University library borrowing rules for students.",
        "Lịch thi đấu bóng đá cuối tuần tại sân vận động.",
    ]
    embeddings = model.encode(
        corpus,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    assert embeddings.shape == (3, cfg.embeddings.embedding_dimension)
    norms = np.linalg.norm(embeddings, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)

    index = faiss.IndexFlatIP(cfg.embeddings.embedding_dimension)
    index.add(embeddings)
    assert index.ntotal == 3

    query_vec = model.encode(
        ["Nội quy mượn sách ở thư viện"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    scores, indices = index.search(query_vec, k=3)

    ranked_indices = indices[0].tolist()
    ranked_scores = scores[0].tolist()

    # Unrelated sports sentence (index 2) must rank below both library sentences.
    assert ranked_indices[-1] == 2
    assert ranked_scores[0] > ranked_scores[-1]
    assert np.isfinite(ranked_scores).all()

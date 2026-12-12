"""Centralized, platform-independent configuration for DocuMind AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from dotenv import load_dotenv

PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

APP_NAME: Final[str] = "DocuMind AI"
APP_SUBTITLE_VI: Final[str] = "Trợ lý hỏi đáp tài liệu thông minh ứng dụng RAG"

# Exact main navigation labels required by PROJECT_SPEC.md Section 4.
NAV_ITEMS: Final[tuple[str, ...]] = (
    "Thư viện tài liệu",
    "Hỏi đáp AI",
    "Truy xuất ngữ nghĩa",
    "Đánh giá hệ thống",
)

SUPPORTED_EXTENSIONS: Final[tuple[str, ...]] = (".pdf", ".docx", ".txt")

_PLACEHOLDER_API_KEYS: Final[frozenset[str]] = frozenset(
    {
        "",
        "your_api_key_here",
        "your_gemini_api_key_here",
        "changeme",
    }
)


def _get_int_env(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to default if invalid."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _get_float_env(name: str, default: float) -> float:
    """Read a float environment variable, falling back to default if invalid."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class PathConfig:
    """Filesystem paths relative to the repository root."""

    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    sample_documents_dir: Path = PROJECT_ROOT / "data" / "sample_documents"
    evaluation_dir: Path = PROJECT_ROOT / "data" / "evaluation"
    outputs_dir: Path = PROJECT_ROOT / "outputs"
    plots_dir: Path = PROJECT_ROOT / "outputs" / "plots"
    assets_dir: Path = PROJECT_ROOT / "assets"
    screenshots_dir: Path = PROJECT_ROOT / "assets" / "screenshots"


@dataclass(frozen=True)
class DocumentConfig:
    """Validation and tokenizer-aware chunking limits for uploaded documents.

    Note: chunk_size_tokens (120) and chunk_overlap_tokens (30) were selected
    using the Phase 4 development benchmark split (Config D), remaining safely
    below MiniLM's verified max_seq_length (128) including special tokens.
    """

    supported_extensions: tuple[str, ...] = SUPPORTED_EXTENSIONS
    max_upload_size_mb: int = 20
    max_documents: int = 25
    chunk_size_tokens: int = 120
    chunk_overlap_tokens: int = 30


@dataclass(frozen=True)
class EmbeddingConfig:
    """Local Sentence Transformers embedding configuration."""

    model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    device: str = "cpu"
    max_seq_length: int = 128
    embedding_dimension: int = 384
    batch_size: int = 32
    normalize_embeddings: bool = True


@dataclass(frozen=True)
class RetrievalConfig:
    """FAISS semantic search and bounded context configuration.

    Note: similarity_threshold (0.35) was selected on the Phase 4 development split
    (100% answerable acceptance), though cosine similarity alone cannot reliably
    filter all domain-adjacent out-of-scope questions. It must not be interpreted
    as answer confidence or factual accuracy.
    """

    default_top_k: int = 5
    similarity_threshold: float = 0.35
    max_context_chunks: int = 5
    max_context_chars: int = 6000
    max_history_turns: int = 4
    max_question_chars: int = 1000


@dataclass(frozen=True)
class GeminiConfig:
    """Gemini API configuration with masked credential representation."""

    api_key: str = ""
    model: str = ""
    max_output_tokens: int = 1024
    temperature: float = 0.2
    timeout_seconds: int = 30
    max_retries: int = 1

    @property
    def is_configured(self) -> bool:
        """Return True when a non-placeholder API key is present."""
        return self.api_key.strip() not in _PLACEHOLDER_API_KEYS

    def __repr__(self) -> str:
        masked = "***" if self.is_configured else "<unset>"
        return (
            f"GeminiConfig(api_key={masked!r}, model={self.model!r}, "
            f"max_output_tokens={self.max_output_tokens}, temperature={self.temperature})"
        )


@dataclass(frozen=True)
class AppConfig:
    """Top-level immutable configuration container for DocuMind AI."""

    paths: PathConfig
    documents: DocumentConfig
    embeddings: EmbeddingConfig
    retrieval: RetrievalConfig
    gemini: GeminiConfig


def load_config(env_path: Path | None = None) -> AppConfig:
    """Load configuration from optional `.env` file and environment variables."""
    target_env = env_path if env_path is not None else PROJECT_ROOT / ".env"
    if target_env.exists():
        load_dotenv(target_env, override=False)

    paths = PathConfig()
    documents = DocumentConfig(
        max_upload_size_mb=max(1, _get_int_env("MAX_UPLOAD_SIZE_MB", 20)),
        max_documents=max(1, _get_int_env("MAX_DOCUMENTS", 25)),
        chunk_size_tokens=max(1, _get_int_env("CHUNK_SIZE_TOKENS", 120)),
        chunk_overlap_tokens=max(0, _get_int_env("CHUNK_OVERLAP_TOKENS", 30)),
    )
    embeddings = EmbeddingConfig(
        model_name=os.getenv(
            "EMBEDDING_MODEL",
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        ).strip()
        or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        device=os.getenv("EMBEDDING_DEVICE", "cpu").strip() or "cpu",
    )
    retrieval = RetrievalConfig(
        default_top_k=max(1, _get_int_env("DEFAULT_TOP_K", 5)),
        similarity_threshold=min(
            1.0, max(-1.0, _get_float_env("SIMILARITY_THRESHOLD", 0.35))
        ),
    )

    raw_model = os.getenv("GEMINI_MODEL", "").strip()
    if raw_model == "your_available_model_id":
        raw_model = ""

    gemini = GeminiConfig(
        api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        model=raw_model,
        max_output_tokens=max(64, _get_int_env("GEMINI_MAX_OUTPUT_TOKENS", 1024)),
        timeout_seconds=max(5, _get_int_env("GEMINI_TIMEOUT_SECONDS", 30)),
        max_retries=max(0, min(3, _get_int_env("GEMINI_MAX_RETRIES", 1))),
    )

    return AppConfig(
        paths=paths,
        documents=documents,
        embeddings=embeddings,
        retrieval=retrieval,
        gemini=gemini,
    )


def update_env_setting(
    key: str,
    value: str,
    env_path: Path | None = None,
) -> Path:
    """Safely update or append a non-secret setting in `.env` without touching other entries."""
    clean_key = key.strip()
    if not clean_key or "=" in clean_key or "KEY" in clean_key.upper() or "SECRET" in clean_key.upper():
        raise ValueError("Chỉ cho phép cập nhật khóa cấu hình không chứa thông tin nhạy cảm.")

    target_env = env_path if env_path is not None else PROJECT_ROOT / ".env"
    new_line = f"{clean_key}={value.strip()}"

    if target_env.exists():
        raw_lines = target_env.read_text(encoding="utf-8").splitlines()
    else:
        raw_lines = []

    updated_lines: list[str] = []
    replaced = False
    for line in raw_lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            lhs, _ = stripped.split("=", 1)
            if lhs.strip() == clean_key:
                updated_lines.append(new_line)
                replaced = True
                continue
        updated_lines.append(line)

    if not replaced:
        updated_lines.append(new_line)

    target_env.write_text("\n".join(updated_lines) + "\n", encoding="utf-8")
    os.environ[clean_key] = value.strip()
    return target_env

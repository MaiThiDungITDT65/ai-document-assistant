"""Local CPU multilingual embedding generation using Sentence Transformers."""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EmbeddingConfig

_MODEL_CACHE: dict[tuple[str, str], SentenceTransformer] = {}


class EmbeddingModelError(RuntimeError):
    """Raised when the local embedding model cannot be loaded or validated."""


def get_cached_sentence_transformer(
    model_name: str,
    *,
    device: str = "cpu",
    local_files_only: bool = True,
) -> tuple[SentenceTransformer, bool]:
    """Return a reusable SentenceTransformer instance from process cache or local HF cache."""
    cache_key = (model_name, device)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key], True

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    try:
        model = SentenceTransformer(
            model_name,
            device=device,
            local_files_only=True,
        )
        _MODEL_CACHE[cache_key] = model
        return model, True
    except Exception as local_exc:
        if local_files_only:
            raise EmbeddingModelError(
                f"Không tìm thấy mô hình embedding '{model_name}' trong bộ nhớ đệm cục bộ. "
                "Vui lòng kiểm tra cấu hình cache HuggingFace hoặc cho phép tải mô hình một lần."
            ) from local_exc

        # Disable Xet transport on Windows to avoid download stalls if network fallback is explicitly enabled.
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        try:
            model = SentenceTransformer(
                model_name,
                device=device,
                local_files_only=False,
            )
            _MODEL_CACHE[cache_key] = model
            return model, False
        except Exception as remote_exc:
            raise EmbeddingModelError(
                f"Không thể tải hoặc khởi tạo mô hình embedding '{model_name}' trên thiết bị '{device}'."
            ) from remote_exc


class EmbeddingService:
    """CPU-compatible wrapper around a cached SentenceTransformer embedding model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        *,
        device: str = "cpu",
        batch_size: int = 32,
        expected_dimension: int = 384,
        local_files_only: bool = True,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("Kích thước batch (batch_size) phải lớn hơn 0.")
        if expected_dimension <= 0:
            raise ValueError("Số chiều vector kỳ vọng phải lớn hơn 0.")

        self.model_name = model_name
        self.device = device
        self.batch_size = int(batch_size)
        self.expected_dimension = int(expected_dimension)

        self._model, self.loaded_from_local_cache = get_cached_sentence_transformer(
            model_name,
            device=device,
            local_files_only=local_files_only,
        )

        actual_dim = self._resolve_model_dimension()
        if actual_dim != self.expected_dimension:
            raise EmbeddingModelError(
                f"Số chiều embedding thực tế ({actual_dim}) không khớp với giá trị kỳ vọng "
                f"({self.expected_dimension}) cho mô hình '{self.model_name}'."
            )

        self.dimension = actual_dim
        self.max_seq_length = int(self._model.max_seq_length)

    @classmethod
    def from_config(
        cls,
        config: EmbeddingConfig,
        *,
        local_files_only: bool = True,
    ) -> EmbeddingService:
        """Instantiate EmbeddingService from an EmbeddingConfig dataclass."""
        return cls(
            model_name=config.model_name,
            device=config.device,
            batch_size=config.batch_size,
            expected_dimension=config.embedding_dimension,
            local_files_only=local_files_only,
        )

    def _resolve_model_dimension(self) -> int:
        """Read embedding dimension using the modern Sentence Transformers API."""
        if hasattr(self._model, "get_embedding_dimension"):
            dim = self._model.get_embedding_dimension()
        else:
            dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise EmbeddingModelError(
                f"Mô hình '{self.model_name}' không cung cấp thông tin số chiều embedding."
            )
        return int(dim)

    @property
    def tokenizer(self) -> Any:
        """Expose the underlying HuggingFace tokenizer for aligned text chunking."""
        return self._model.tokenizer

    @staticmethod
    def _ensure_normalized_float32(array: np.ndarray, expected_dim: int) -> np.ndarray:
        """Guarantee contiguous float32 L2-normalized 2D vectors."""
        vectors = np.ascontiguousarray(array, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = np.ascontiguousarray(vectors.reshape(1, -1), dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != expected_dim:
            raise EmbeddingModelError(
                f"Kích thước ma trận vector không hợp lệ: {vectors.shape}, kỳ vọng (*, {expected_dim})."
            )
        if not np.isfinite(vectors).all():
            raise EmbeddingModelError("Vector embedding chứa giá trị không hợp lệ (NaN hoặc Inf).")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        safe_norms = np.where(norms > 0.0, norms, 1.0)
        normalized = vectors / safe_norms
        return np.ascontiguousarray(normalized, dtype=np.float32)

    def embed_texts(
        self,
        texts: Sequence[str],
        *,
        batch_size: int | None = None,
    ) -> np.ndarray:
        """Generate normalized contiguous float32 embeddings for a batch of texts."""
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)

        effective_batch = self.batch_size if batch_size is None else int(batch_size)
        if effective_batch <= 0:
            raise ValueError("Kích thước batch (batch_size) phải lớn hơn 0.")

        text_list = [str(t) for t in texts]
        encoded = self._model.encode(
            text_list,
            batch_size=effective_batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return self._ensure_normalized_float32(encoded, self.dimension)

    def embed_query(self, query: str) -> np.ndarray:
        """Generate a normalized contiguous 1D float32 embedding vector for a query."""
        cleaned = query.strip() if isinstance(query, str) else ""
        if not cleaned:
            raise ValueError("Câu truy vấn không được để trống.")

        matrix = self.embed_texts([cleaned], batch_size=1)
        return np.ascontiguousarray(matrix[0], dtype=np.float32)

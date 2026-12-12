"""Session-isolated in-memory FAISS IndexFlatIP vector store."""

from __future__ import annotations

from typing import Sequence

import faiss
import numpy as np

from src.models import TextChunk


class VectorStoreError(RuntimeError):
    """Raised when vector validation or FAISS index construction fails."""


class FaissVectorStore:
    """In-memory FAISS IndexFlatIP store with strict chunk metadata synchronization.

    Each instance owns completely isolated state (vectors, FAISS index, and chunk
    metadata) and does not persist user-specific indexes to disk by default.
    """

    def __init__(self, dimension: int = 384) -> None:
        if dimension <= 0:
            raise ValueError("Số chiều vector của FAISS phải lớn hơn 0.")
        self._dimension = int(dimension)
        self._index: faiss.IndexFlatIP = faiss.IndexFlatIP(self._dimension)
        self._chunks: list[TextChunk] = []
        self._vectors: np.ndarray = np.empty((0, self._dimension), dtype=np.float32)
        self._chunk_ids: set[str] = set()
        self._doc_ids: set[str] = set()

    @property
    def dimension(self) -> int:
        """Return configured vector dimensionality."""
        return self._dimension

    @property
    def ntotal(self) -> int:
        """Return total number of vectors currently indexed in FAISS."""
        return int(self._index.ntotal)

    @property
    def chunk_count(self) -> int:
        """Return total number of stored chunk metadata records."""
        return len(self._chunks)

    @property
    def document_ids(self) -> tuple[str, ...]:
        """Return sorted unique document IDs currently in the store."""
        return tuple(sorted(self._doc_ids))

    @property
    def chunks(self) -> tuple[TextChunk, ...]:
        """Return immutable snapshot of stored TextChunk records."""
        return tuple(self._chunks)

    def _validate_and_normalize_vectors(
        self,
        embeddings: np.ndarray,
        expected_count: int,
    ) -> np.ndarray:
        """Validate shape, finiteness, and L2 normalization for float32 vectors."""
        if expected_count == 0:
            if embeddings.size == 0:
                return np.empty((0, self._dimension), dtype=np.float32)
            raise VectorStoreError(
                "Danh sách chunk rỗng nhưng mảng vector đầu vào lại khác rỗng."
            )

        arr = np.ascontiguousarray(embeddings, dtype=np.float32)
        if arr.ndim != 2 or arr.shape != (expected_count, self._dimension):
            raise VectorStoreError(
                f"Kích thước embedding không hợp lệ: nhận {arr.shape}, "
                f"kỳ vọng ({expected_count}, {self._dimension})."
            )
        if not np.isfinite(arr).all():
            raise VectorStoreError("Mảng embedding chứa giá trị không hợp lệ (NaN hoặc Inf).")

        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        if np.any(norms <= 0.0):
            raise VectorStoreError("Không thể lập chỉ mục vector có chuẩn L2 bằng 0.")

        normalized = arr / norms
        return np.ascontiguousarray(normalized, dtype=np.float32)

    def _build_state(
        self,
        chunks: Sequence[TextChunk],
        vectors: np.ndarray,
    ) -> tuple[faiss.IndexFlatIP, list[TextChunk], np.ndarray, set[str], set[str]]:
        """Build a complete index + metadata state before atomic swap."""
        chunk_list = list(chunks)
        norm_vectors = self._validate_and_normalize_vectors(vectors, len(chunk_list))

        seen_ids: set[str] = set()
        doc_ids: set[str] = set()
        for chunk in chunk_list:
            if chunk.chunk_id in seen_ids:
                raise VectorStoreError(
                    f"Phát hiện chunk_id trùng lặp '{chunk.chunk_id}' khi dựng chỉ mục."
                )
            seen_ids.add(chunk.chunk_id)
            doc_ids.add(chunk.doc_id)

        new_index = faiss.IndexFlatIP(self._dimension)
        if chunk_list:
            new_index.add(norm_vectors)

        if int(new_index.ntotal) != len(chunk_list):
            raise VectorStoreError(
                f"Trạng thái chỉ mục FAISS không đồng bộ: ntotal={new_index.ntotal}, "
                f"chunks={len(chunk_list)}."
            )

        return new_index, chunk_list, norm_vectors, seen_ids, doc_ids

    def _commit_state(
        self,
        state: tuple[faiss.IndexFlatIP, list[TextChunk], np.ndarray, set[str], set[str]],
    ) -> None:
        """Atomically replace internal index and metadata state."""
        new_index, chunk_list, norm_vectors, seen_ids, doc_ids = state
        self._index = new_index
        self._chunks = chunk_list
        self._vectors = norm_vectors
        self._chunk_ids = seen_ids
        self._doc_ids = doc_ids

    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: np.ndarray,
        *,
        skip_duplicate_docs: bool = True,
    ) -> int:
        """Add chunks and normalized embeddings atomically, preserving distinct source refs."""
        if not chunks:
            if embeddings.size != 0:
                raise VectorStoreError(
                    "Không có chunk nào được cung cấp nhưng mảng embedding khác rỗng."
                )
            return 0

        incoming_vectors = self._validate_and_normalize_vectors(embeddings, len(chunks))

        existing_doc_ids = set(self._doc_ids)
        seen_chunk_ids = set(self._chunk_ids)
        accepted_indices: list[int] = []
        accepted_chunks: list[TextChunk] = []

        for idx, chunk in enumerate(chunks):
            if skip_duplicate_docs and chunk.doc_id in existing_doc_ids:
                continue
            if chunk.chunk_id in seen_chunk_ids:
                continue
            seen_chunk_ids.add(chunk.chunk_id)
            accepted_indices.append(idx)
            accepted_chunks.append(chunk)

        if not accepted_chunks:
            return 0

        added_vectors = np.ascontiguousarray(
            incoming_vectors[accepted_indices], dtype=np.float32
        )
        combined_chunks = [*self._chunks, *accepted_chunks]
        if len(self._chunks) > 0:
            combined_vectors = np.ascontiguousarray(
                np.vstack([self._vectors, added_vectors]), dtype=np.float32
            )
        else:
            combined_vectors = added_vectors

        state = self._build_state(combined_chunks, combined_vectors)
        self._commit_state(state)
        return len(accepted_chunks)

    def rebuild(self, chunks: Sequence[TextChunk], embeddings: np.ndarray) -> None:
        """Atomically rebuild the entire index; preserves existing state on validation failure."""
        state = self._build_state(chunks, embeddings)
        self._commit_state(state)

    def remove_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to `doc_id` and atomically rebuild the index."""
        if doc_id not in self._doc_ids:
            return 0

        keep_indices = [
            idx for idx, chunk in enumerate(self._chunks) if chunk.doc_id != doc_id
        ]
        removed_count = len(self._chunks) - len(keep_indices)

        if not keep_indices:
            self.clear()
            return removed_count

        remaining_chunks = [self._chunks[idx] for idx in keep_indices]
        remaining_vectors = np.ascontiguousarray(
            self._vectors[keep_indices], dtype=np.float32
        )
        state = self._build_state(remaining_chunks, remaining_vectors)
        self._commit_state(state)
        return removed_count

    def clear(self) -> None:
        """Reset the vector store to an empty FAISS index."""
        state = self._build_state([], np.empty((0, self._dimension), dtype=np.float32))
        self._commit_state(state)

    def _prepare_query_vector(self, query_embedding: np.ndarray) -> np.ndarray:
        """Validate and normalize a single query embedding for IndexFlatIP search."""
        vec = np.ascontiguousarray(query_embedding, dtype=np.float32)
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        if vec.ndim != 2 or vec.shape != (1, self._dimension):
            raise VectorStoreError(
                f"Kích thước vector truy vấn không hợp lệ: {vec.shape}, "
                f"kỳ vọng (1, {self._dimension})."
            )
        if not np.isfinite(vec).all():
            raise VectorStoreError("Vector truy vấn chứa giá trị không hợp lệ (NaN hoặc Inf).")

        norm = float(np.linalg.norm(vec))
        if norm <= 0.0:
            raise VectorStoreError("Vector truy vấn có chuẩn L2 bằng 0.")
        return np.ascontiguousarray(vec / norm, dtype=np.float32)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        *,
        doc_ids: Sequence[str] | set[str] | None = None,
    ) -> list[tuple[TextChunk, float]]:
        """Return up to `top_k` (TextChunk, cosine_similarity) pairs ranked descending.

        When `doc_ids` is provided, candidate chunks are filtered BEFORE running Top-k
        similarity search so unrelated documents cannot crowd out matching documents.
        """
        if top_k <= 0:
            raise ValueError("Tham số top_k phải lớn hơn 0.")

        query_vec = self._prepare_query_vector(query_embedding)
        if self.ntotal == 0:
            return []

        if doc_ids is not None:
            allowed_ids = set(doc_ids)
            if not allowed_ids:
                return []

            matching_indices = [
                idx for idx, chunk in enumerate(self._chunks) if chunk.doc_id in allowed_ids
            ]
            if not matching_indices:
                return []

            candidate_chunks = [self._chunks[idx] for idx in matching_indices]
            candidate_vectors = np.ascontiguousarray(
                self._vectors[matching_indices], dtype=np.float32
            )
            search_index = faiss.IndexFlatIP(self._dimension)
            search_index.add(candidate_vectors)
            k = min(int(top_k), len(candidate_chunks))
            scores, indices = search_index.search(query_vec, k)
            target_chunks = candidate_chunks
        else:
            k = min(int(top_k), self.ntotal)
            scores, indices = self._index.search(query_vec, k)
            target_chunks = self._chunks

        results: list[tuple[TextChunk, float]] = []
        for raw_idx, raw_score in zip(indices[0].tolist(), scores[0].tolist()):
            if raw_idx < 0 or raw_idx >= len(target_chunks):
                continue
            clipped_score = float(max(-1.0, min(1.0, raw_score)))
            results.append((target_chunks[raw_idx], clipped_score))
        return results

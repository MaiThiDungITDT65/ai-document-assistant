"""Semantic retriever combining local query embedding and FAISS cosine similarity."""

from __future__ import annotations

import time
from typing import Any, Sequence

from src.models import RetrievalResponse, RetrievedChunk
from src.vector_store import FaissVectorStore


class SemanticRetriever:
    """Retrieve ranked document passages via FAISS inner-product cosine similarity.

    Note:
        - ``default_similarity_threshold`` (0.35) is a provisional initial value
          intended for later empirical benchmark tuning.
        - Cosine similarity measures vector proximity in embedding space; it is NOT
          an answer confidence score or a probability of factual accuracy.
        - Threshold-based filtering helps suppress weak matches, but cannot reliably
          detect every out-of-scope question on its own.
    """

    def __init__(
        self,
        embedding_service: Any,
        vector_store: FaissVectorStore,
        *,
        default_top_k: int = 5,
        default_similarity_threshold: float = 0.35,
    ) -> None:
        if default_top_k <= 0:
            raise ValueError("Giá trị top_k mặc định phải lớn hơn 0.")
        if not -1.0 <= default_similarity_threshold <= 1.0:
            raise ValueError("Ngưỡng độ tương đồng mặc định phải nằm trong khoảng [-1.0, 1.0].")

        self.embedding_service = embedding_service
        self.vector_store = vector_store
        self.default_top_k = int(default_top_k)
        self.default_similarity_threshold = float(default_similarity_threshold)

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        doc_ids: Sequence[str] | set[str] | None = None,
    ) -> RetrievalResponse:
        """Embed a query, search FAISS, filter by threshold, and return ranked evidence."""
        cleaned_query = query.strip() if isinstance(query, str) else ""
        if not cleaned_query:
            raise ValueError("Vui lòng nhập câu hỏi hoặc từ khóa tìm kiếm hợp lệ.")

        effective_top_k = self.default_top_k if top_k is None else int(top_k)
        effective_threshold = (
            self.default_similarity_threshold
            if similarity_threshold is None
            else float(similarity_threshold)
        )

        if effective_top_k <= 0:
            raise ValueError("Tham số top_k phải lớn hơn 0.")
        if not -1.0 <= effective_threshold <= 1.0:
            raise ValueError("Ngưỡng độ tương đồng phải nằm trong khoảng [-1.0, 1.0].")

        filtered_tuple = tuple(sorted(set(doc_ids))) if doc_ids is not None else None
        start_time = time.perf_counter()

        if self.vector_store.ntotal == 0:
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            return RetrievalResponse(
                query=cleaned_query,
                results=(),
                latency_ms=latency_ms,
                top_k=effective_top_k,
                similarity_threshold=effective_threshold,
                total_candidates=0,
                filtered_doc_ids=filtered_tuple,
            )

        query_embedding = self.embedding_service.embed_query(cleaned_query)
        candidates = self.vector_store.search(
            query_embedding,
            top_k=effective_top_k,
            doc_ids=doc_ids,
        )

        # Threshold filtering suppresses weak candidates, though it does not guarantee
        # complete detection of all out-of-scope queries.
        kept = [
            (chunk, score)
            for chunk, score in candidates
            if score >= effective_threshold
        ]

        ranked_results = tuple(
            RetrievedChunk(
                rank=rank,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                doc_name=chunk.doc_name,
                doc_type=chunk.doc_type,
                source_location=chunk.source_location,
                text=chunk.text,
                similarity=score,
                page_number=chunk.page_number,
                paragraph_number=chunk.paragraph_number,
                line_start=chunk.line_start,
                line_end=chunk.line_end,
            )
            for rank, (chunk, score) in enumerate(kept, start=1)
        )

        latency_ms = (time.perf_counter() - start_time) * 1000.0
        return RetrievalResponse(
            query=cleaned_query,
            results=ranked_results,
            latency_ms=latency_ms,
            top_k=effective_top_k,
            similarity_threshold=effective_threshold,
            total_candidates=len(candidates),
            filtered_doc_ids=filtered_tuple,
        )

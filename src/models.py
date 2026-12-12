"""Typed data structures for document processing, chunking, and retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DocumentType = Literal["pdf", "docx", "txt"]

GenerationStatus = Literal[
    "success",
    "not_configured",
    "invalid_api_key",
    "model_unavailable",
    "quota_exceeded",
    "rate_limited",
    "timeout",
    "network_error",
    "safety_blocked",
    "empty_response",
    "api_error",
    "skipped_no_evidence",
    "disabled",
]

ResponseMode = Literal[
    "rag_generated",
    "retrieval_only",
    "insufficient_evidence",
]

CitationValidationStatus = Literal[
    "valid",
    "invalid_citations",
    "mixed_citations",
    "malformed_citations",
    "missing_citations",
    "not_required_insufficient_evidence",
    "not_applicable",
]


@dataclass(frozen=True)
class SourceSegment:
    """A normalized source unit extracted from a document (page, paragraph, or line block)."""

    segment_index: int
    text: str
    page_number: int | None = None
    paragraph_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    source_location: str = ""


@dataclass(frozen=True)
class Document:
    """A validated, normalized document with preserved source segment metadata."""

    doc_id: str
    name: str
    doc_type: DocumentType
    content_hash: str
    size_bytes: int
    segments: tuple[SourceSegment, ...]
    page_count: int | None = None
    paragraph_count: int | None = None
    line_count: int | None = None

    @property
    def full_text(self) -> str:
        """Return joined normalized text across all source segments."""
        return "\n\n".join(segment.text for segment in self.segments)

    @property
    def unit_count(self) -> int:
        """Return the primary structural unit count for display (pages, paragraphs, or lines)."""
        if self.page_count is not None:
            return self.page_count
        if self.paragraph_count is not None:
            return self.paragraph_count
        if self.line_count is not None:
            return self.line_count
        return len(self.segments)


@dataclass(frozen=True)
class TextChunk:
    """A tokenizer-bounded text chunk mapped back to its original document source."""

    chunk_id: str
    doc_id: str
    doc_name: str
    doc_type: DocumentType
    chunk_index: int
    text: str
    token_count: int
    page_number: int | None = None
    paragraph_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None
    source_location: str = ""
    start_char: int = 0
    end_char: int = 0
    content_hash: str = ""


@dataclass(frozen=True)
class RetrievedChunk:
    """A ranked semantic search match returned by the retriever.

    Note: ``similarity`` is the cosine similarity between normalized query and
    chunk vectors; it is not an answer confidence score or factual accuracy probability.
    """

    rank: int
    chunk_id: str
    doc_id: str
    doc_name: str
    doc_type: DocumentType
    source_location: str
    text: str
    similarity: float
    page_number: int | None = None
    paragraph_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None


@dataclass(frozen=True)
class RetrievalResponse:
    """Structured output of a semantic retrieval call."""

    query: str
    results: tuple[RetrievedChunk, ...]
    latency_ms: float
    top_k: int
    similarity_threshold: float
    total_candidates: int
    filtered_doc_ids: tuple[str, ...] | None = None


@dataclass(frozen=True)
class GenerationResult:
    """Structured output of a Gemini text generation request."""

    text: str
    model: str
    status: GenerationStatus
    latency_ms: float
    attempts: int
    finish_reason: str | None = None
    user_message: str | None = None

    @property
    def ok(self) -> bool:
        """Return True only when generation succeeded with non-empty text."""
        return self.status == "success" and bool(self.text.strip())


@dataclass(frozen=True)
class SourceReference:
    """Retrieved evidence chunk bound to a structured source identifier such as [S1]."""

    source_id: str
    label: str
    chunk_id: str
    doc_id: str
    doc_name: str
    doc_type: DocumentType
    source_location: str
    text: str
    rank: int
    similarity: float
    page_number: int | None = None
    paragraph_number: int | None = None
    line_start: int | None = None
    line_end: int | None = None


@dataclass(frozen=True)
class CitationValidationResult:
    """Outcome of validating citation identifiers in a generated answer.

    Note: Citation ID validity checks syntactic and source-ID correspondence only;
    it does not prove factual correctness or semantic entailment.
    """

    status: CitationValidationStatus
    valid_source_ids: tuple[str, ...]
    invalid_source_ids: tuple[str, ...]
    malformed_references: tuple[str, ...]
    cited_sources: tuple[SourceReference, ...]
    warning_message: str | None = None


@dataclass(frozen=True)
class ConversationTurn:
    """Single user/assistant exchange stored in bounded session history."""

    question: str
    answer: str
    cited_source_ids: tuple[str, ...] = ()
    cited_doc_ids: tuple[str, ...] = ()
    response_mode: ResponseMode = "rag_generated"


@dataclass(frozen=True)
class RAGResponse:
    """Complete structured response from the DocuMind AI RAG pipeline."""

    question: str
    retrieval_query: str
    answer: str
    retrieved_sources: tuple[SourceReference, ...]
    cited_sources: tuple[SourceReference, ...]
    invalid_citation_ids: tuple[str, ...]
    citation_validation: CitationValidationResult
    citation_status: CitationValidationStatus
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    model: str
    generation_status: GenerationStatus
    response_mode: ResponseMode
    insufficient_evidence: bool
    user_message: str | None = None
    attempts: int = 0

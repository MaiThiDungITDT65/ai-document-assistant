"""Session-isolated state management and cached resource helpers for Streamlit."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable, Iterable

import streamlit as st

from src.config import AppConfig, load_config
from src.document_loader import (
    DocumentLoadError,
    DuplicateDocumentError,
    load_document,
    load_document_from_bytes,
)
from src.embeddings import EmbeddingService
from src.llm_client import GeminiClient
from src.models import Document, TextChunk
from src.rag_pipeline import RAGPipeline
from src.retriever import SemanticRetriever
from src.text_splitter import TokenizerTextSplitter
from src.vector_store import FaissVectorStore


@st.cache_resource(max_entries=1)
def get_embedding_service(
    model_name: str,
    device: str,
    batch_size: int,
    expected_dimension: int,
) -> EmbeddingService:
    """Cache the CPU multilingual embedding model once across Streamlit sessions."""
    return EmbeddingService(
        model_name=model_name,
        device=device,
        batch_size=batch_size,
        expected_dimension=expected_dimension,
        local_files_only=True,
    )


def create_llm_client(cfg: AppConfig) -> GeminiClient:
    """Instantiate a GeminiClient from AppConfig (isolated for test mocking)."""
    return GeminiClient(config=cfg.gemini)


def get_cached_embedder(cfg: AppConfig) -> EmbeddingService:
    """Return the process-cached EmbeddingService matching AppConfig."""
    return get_embedding_service(
        cfg.embeddings.model_name,
        cfg.embeddings.device,
        cfg.embeddings.batch_size,
        cfg.embeddings.embedding_dimension,
    )


def init_session_state() -> None:
    """Initialize strictly session-isolated state without triggering API calls or indexing."""
    if "app_config" not in st.session_state:
        st.session_state.app_config = load_config()

    cfg: AppConfig = st.session_state.app_config

    if "outputs_dir" not in st.session_state:
        st.session_state.outputs_dir = cfg.paths.outputs_dir
    if "documents" not in st.session_state:
        st.session_state.documents = {}
    if "doc_chunks" not in st.session_state:
        st.session_state.doc_chunks = {}
    if "vector_store" not in st.session_state:
        st.session_state.vector_store = FaissVectorStore(
            dimension=cfg.embeddings.embedding_dimension
        )
    if "indexed_doc_ids" not in st.session_state:
        st.session_state.indexed_doc_ids = set()
    if "index_dirty" not in st.session_state:
        st.session_state.index_dirty = False
    if "processed_upload_sigs" not in st.session_state:
        st.session_state.processed_upload_sigs = set()
    if "sample_loaded_flag" not in st.session_state:
        st.session_state.sample_loaded_flag = False
    if "confirm_clear_library" not in st.session_state:
        st.session_state.confirm_clear_library = False

    if "llm_client" not in st.session_state:
        st.session_state.llm_client = create_llm_client(cfg)
    if "enable_generation" not in st.session_state:
        st.session_state.enable_generation = st.session_state.llm_client.is_available
    if "gemini_live_status" not in st.session_state:
        st.session_state.gemini_live_status = "Chưa kiểm chứng trong phiên"

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "chat_top_k" not in st.session_state:
        st.session_state.chat_top_k = cfg.retrieval.default_top_k
    if "chat_threshold" not in st.session_state:
        st.session_state.chat_threshold = cfg.retrieval.similarity_threshold

    if "explorer_top_k" not in st.session_state:
        st.session_state.explorer_top_k = cfg.retrieval.default_top_k
    if "explorer_threshold" not in st.session_state:
        st.session_state.explorer_threshold = cfg.retrieval.similarity_threshold
    if "explorer_last_response" not in st.session_state:
        st.session_state.explorer_last_response = None

    if "rag_pipeline" not in st.session_state:
        emb_service = get_cached_embedder(cfg)
        retriever = SemanticRetriever(
            emb_service,
            st.session_state.vector_store,
            default_top_k=cfg.retrieval.default_top_k,
            default_similarity_threshold=cfg.retrieval.similarity_threshold,
        )
        st.session_state.rag_pipeline = RAGPipeline(
            retriever,
            st.session_state.llm_client,
            retrieval_config=cfg.retrieval,
            enable_generation=st.session_state.enable_generation,
        )


def _existing_content_hashes() -> set[str]:
    docs: dict[str, Document] = st.session_state.documents
    return {doc.content_hash for doc in docs.values()}


def add_uploaded_files(uploaded_files: Iterable[Any]) -> list[tuple[str, str, str]]:
    """Process newly uploaded Streamlit files in memory without duplicate reparsing.

    Returns a list of ``(level, filename, message_vi)`` tuples for new files processed.
    """
    cfg: AppConfig = st.session_state.app_config
    docs: dict[str, Document] = st.session_state.documents
    processed_sigs: set[tuple[str, int, str]] = st.session_state.processed_upload_sigs
    outcomes: list[tuple[str, str, str]] = []

    for uploaded in uploaded_files:
        raw_bytes = uploaded.getvalue()
        payload_hash = hashlib.sha256(raw_bytes).hexdigest()
        sig = (uploaded.name, len(raw_bytes), payload_hash)
        if sig in processed_sigs:
            continue

        if len(docs) >= cfg.documents.max_documents:
            outcomes.append(
                (
                    "warning",
                    uploaded.name,
                    f"Đã đạt giới hạn tối đa {cfg.documents.max_documents} tài liệu trong phiên. "
                    f"Không thể nạp thêm '{uploaded.name}'.",
                )
            )
            processed_sigs.add(sig)
            continue

        try:
            doc = load_document_from_bytes(
                uploaded.name,
                raw_bytes,
                max_upload_size_mb=cfg.documents.max_upload_size_mb,
                existing_hashes=_existing_content_hashes(),
            )
        except DuplicateDocumentError as exc:
            processed_sigs.add(sig)
            outcomes.append(("info", uploaded.name, str(exc)))
            continue
        except DocumentLoadError as exc:
            processed_sigs.add(sig)
            outcomes.append(("error", uploaded.name, str(exc)))
            continue
        except Exception:
            processed_sigs.add(sig)
            outcomes.append(
                (
                    "error",
                    uploaded.name,
                    f"Không thể xử lý tệp '{uploaded.name}'. Vui lòng kiểm tra định dạng và nội dung tệp.",
                )
            )
            continue

        docs[doc.doc_id] = doc
        processed_sigs.add(sig)
        st.session_state.index_dirty = True
        outcomes.append(
            (
                "success",
                doc.name,
                f"Đã nạp '{doc.name}' ({len(doc.segments)} đoạn nguồn, chưa lập chỉ mục).",
            )
        )

    return outcomes


def load_sample_knowledge_base() -> tuple[int, int, list[str]]:
    """Load the 6 fictional academic sample documents without duplicating existing ones."""
    cfg: AppConfig = st.session_state.app_config
    sample_dir: Path = cfg.paths.sample_documents_dir
    if not sample_dir.is_dir():
        return 0, 0, [f"Không tìm thấy thư mục tài liệu mẫu '{sample_dir.name}'."]

    docs: dict[str, Document] = st.session_state.documents
    added_count = 0
    skipped_count = 0
    messages: list[str] = []

    for path in sorted(sample_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in cfg.documents.supported_extensions:
            continue

        if len(docs) >= cfg.documents.max_documents:
            messages.append(
                f"Đã đạt giới hạn tối đa {cfg.documents.max_documents} tài liệu trong phiên."
            )
            break

        try:
            doc = load_document(
                path,
                max_upload_size_mb=cfg.documents.max_upload_size_mb,
                existing_hashes=_existing_content_hashes(),
            )
        except DuplicateDocumentError:
            skipped_count += 1
            continue
        except DocumentLoadError as exc:
            messages.append(str(exc))
            continue

        docs[doc.doc_id] = doc
        added_count += 1

    if added_count > 0:
        st.session_state.index_dirty = True
        st.session_state.sample_loaded_flag = True
    elif skipped_count > 0:
        st.session_state.sample_loaded_flag = True

    return added_count, skipped_count, messages


def build_or_rebuild_index(
    progress_callback: Callable[[float, str], None] | None = None,
) -> tuple[bool, str]:
    """Chunk all active documents, generate local CPU embeddings, and rebuild FAISS atomically."""
    cfg: AppConfig = st.session_state.app_config
    docs: dict[str, Document] = st.session_state.documents
    store: FaissVectorStore = st.session_state.vector_store

    if not docs:
        store.clear()
        st.session_state.doc_chunks = {}
        st.session_state.indexed_doc_ids = set()
        st.session_state.index_dirty = False
        return True, "Thư viện tài liệu đang trống. Chỉ mục FAISS đã được làm sạch."

    try:
        if progress_callback:
            progress_callback(0.15, "Đang chuẩn bị mô hình embedding tiếng Việt/đa ngữ...")
        emb_service = get_cached_embedder(cfg)
        splitter = TokenizerTextSplitter(
            emb_service.tokenizer,
            max_seq_length=emb_service.max_seq_length,
            chunk_size=cfg.documents.chunk_size_tokens,
            chunk_overlap=cfg.documents.chunk_overlap_tokens,
        )

        if progress_callback:
            progress_callback(0.40, "Đang tách đoạn văn bản theo giới hạn token của mô hình...")
        new_doc_chunks: dict[str, list[TextChunk]] = {}
        all_chunks: list[TextChunk] = []
        for doc_id, doc in docs.items():
            chunks = splitter.split_document(doc)
            new_doc_chunks[doc_id] = chunks
            all_chunks.extend(chunks)

        if progress_callback:
            progress_callback(
                0.70,
                f"Đang tạo vector embedding 384 chiều cho {len(all_chunks)} đoạn văn bản trên CPU...",
            )
        vectors = emb_service.embed_texts(
            [chunk.text for chunk in all_chunks],
            batch_size=cfg.embeddings.batch_size,
        )

        if progress_callback:
            progress_callback(0.90, "Đang dựng chỉ mục FAISS IndexFlatIP...")
        store.rebuild(all_chunks, vectors)

        st.session_state.doc_chunks = new_doc_chunks
        st.session_state.indexed_doc_ids = set(docs.keys())
        st.session_state.index_dirty = False
        st.session_state.explorer_last_response = None

        if progress_callback:
            progress_callback(1.0, "Hoàn tất lập chỉ mục tài liệu.")
        return (
            True,
            f"Đã lập chỉ mục thành công {len(docs)} tài liệu ({len(all_chunks)} đoạn văn bản, {store.ntotal} vector).",
        )
    except Exception:
        return (
            False,
            "Không thể lập chỉ mục tài liệu lúc này. Trạng thái chỉ mục hợp lệ trước đó vẫn được giữ nguyên.",
        )


def remove_single_document(doc_id: str) -> str:
    """Remove one document and update FAISS index and stale-history flags."""
    docs: dict[str, Document] = st.session_state.documents
    if doc_id not in docs:
        return "Tài liệu không còn tồn tại trong thư viện."

    doc = docs.pop(doc_id)
    st.session_state.doc_chunks.pop(doc_id, None)
    st.session_state.vector_store.remove_document(doc_id)
    st.session_state.indexed_doc_ids.discard(doc_id)
    st.session_state.index_dirty = set(docs.keys()) != st.session_state.indexed_doc_ids
    st.session_state.explorer_last_response = None
    st.session_state.sample_loaded_flag = False
    return f"Đã xóa tài liệu '{doc.name}' và cập nhật chỉ mục."


def clear_document_library() -> None:
    """Clear all documents, chunks, upload signatures, and FAISS index in the current session."""
    st.session_state.documents = {}
    st.session_state.doc_chunks = {}
    st.session_state.vector_store.clear()
    st.session_state.indexed_doc_ids = set()
    st.session_state.index_dirty = False
    st.session_state.processed_upload_sigs = set()
    st.session_state.sample_loaded_flag = False
    st.session_state.confirm_clear_library = False
    st.session_state.explorer_last_response = None


def clear_chat_history() -> None:
    """Clear current session chat messages and bounded RAG conversation memory."""
    st.session_state.chat_messages = []
    if "rag_pipeline" in st.session_state:
        st.session_state.rag_pipeline.clear_history()

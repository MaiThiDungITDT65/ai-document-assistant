"""Tokenizer-aware text splitting preserving Vietnamese diacritics and source metadata."""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

from src.models import Document, SourceSegment, TextChunk


class TokenizerTextSplitter:
    """Split documents into chunks bounded by the embedding model's actual tokenizer.

    Initial defaults (chunk_size=110, chunk_overlap=25 for max_seq_length=128) are
    provisional settings intended for empirical benchmark tuning in later phases.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        max_seq_length: int = 128,
        chunk_size: int = 110,
        chunk_overlap: int = 25,
    ) -> None:
        if tokenizer is None:
            raise ValueError("Tokenizer không được để trống.")

        self.tokenizer = tokenizer
        self.max_seq_length = int(max_seq_length)
        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)

        if hasattr(tokenizer, "num_special_tokens_to_add"):
            self.num_special_tokens = int(tokenizer.num_special_tokens_to_add(pair=False))
        else:
            self.num_special_tokens = 2

        self.effective_max_tokens = self.max_seq_length - self.num_special_tokens

        if self.effective_max_tokens <= 0:
            raise ValueError(
                f"max_seq_length ({self.max_seq_length}) phải lớn hơn số special token ({self.num_special_tokens})."
            )
        if self.chunk_size <= 0:
            raise ValueError("Kích thước chunk (chunk_size) phải lớn hơn 0.")
        if self.chunk_overlap < 0:
            raise ValueError("Độ chồng lấp (chunk_overlap) không được âm.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"Độ chồng lấp ({self.chunk_overlap}) phải nhỏ hơn kích thước chunk ({self.chunk_size})."
            )
        if self.chunk_size > self.effective_max_tokens:
            raise ValueError(
                f"Kích thước chunk ({self.chunk_size} token) vượt quá giới hạn hiệu dụng của mô hình "
                f"({self.effective_max_tokens} token nội dung cho max_seq_length={self.max_seq_length})."
            )

    def count_tokens(self, text: str, *, include_special_tokens: bool = True) -> int:
        """Count exact tokens produced by the underlying tokenizer without truncation."""
        if not text:
            return self.num_special_tokens if include_special_tokens else 0
        encoded = self.tokenizer(
            text,
            add_special_tokens=include_special_tokens,
            truncation=False,
        )
        return len(encoded["input_ids"])

    def _snap_end_to_boundary(
        self,
        text: str,
        char_start: int,
        char_end: int,
    ) -> int:
        """Snap a chunk end backward to nearby whitespace/punctuation inside the trailing 20%."""
        span_len = char_end - char_start
        if span_len < 20:
            return char_end

        min_cut = char_start + int(span_len * 0.80)
        for idx in range(char_end, min_cut, -1):
            ch = text[idx - 1]
            if ch.isspace() or ch in ".!?;:\n":
                return idx
        return char_end

    def _split_text_with_offsets(
        self,
        text: str,
    ) -> list[tuple[str, int, int, int]]:
        """Split a single text block into (chunk_text, start_char, end_char, total_tokens)."""
        cleaned = text.strip()
        if not cleaned:
            return []

        total_with_special = self.count_tokens(cleaned, include_special_tokens=True)
        max_allowed_total = min(
            self.max_seq_length,
            self.chunk_size + self.num_special_tokens,
        )
        if total_with_special <= max_allowed_total:
            return [(cleaned, 0, len(cleaned), total_with_special)]

        encoded = self.tokenizer(
            cleaned,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        offsets: list[tuple[int, int]] = encoded["offset_mapping"]
        n_tokens = len(offsets)
        if n_tokens == 0:
            return []

        results: list[tuple[str, int, int, int]] = []
        start_idx = 0

        while start_idx < n_tokens:
            # Advance past degenerate zero-length offset tokens if any appear at start.
            while start_idx < n_tokens and offsets[start_idx][1] <= offsets[start_idx][0]:
                start_idx += 1
            if start_idx >= n_tokens:
                break

            char_start = offsets[start_idx][0]
            end_idx = min(start_idx + self.chunk_size, n_tokens)
            char_end = max(char_start, offsets[end_idx - 1][1])

            if end_idx < n_tokens and char_end > char_start:
                snapped_end = self._snap_end_to_boundary(cleaned, char_start, char_end)
                if snapped_end < char_end:
                    # Align token end_idx with the snapped character boundary.
                    aligned_end = end_idx
                    while aligned_end > start_idx + 1 and offsets[aligned_end - 1][1] > snapped_end:
                        aligned_end -= 1
                    if aligned_end > start_idx:
                        end_idx = aligned_end
                        char_end = max(char_start, offsets[end_idx - 1][1])

            candidate = cleaned[char_start:char_end].strip()
            actual_tokens = (
                self.count_tokens(candidate, include_special_tokens=True)
                if candidate
                else 0
            )

            # Re-tokenizing a decoded substring can occasionally introduce extra subwords;
            # shrink token-by-token until the final chunk strictly fits within max_allowed_total.
            while actual_tokens > max_allowed_total and end_idx > start_idx + 1:
                end_idx -= 1
                char_end = max(char_start, offsets[end_idx - 1][1])
                candidate = cleaned[char_start:char_end].strip()
                actual_tokens = (
                    self.count_tokens(candidate, include_special_tokens=True)
                    if candidate
                    else 0
                )

            if candidate and actual_tokens <= self.max_seq_length:
                # Recompute exact trimmed offsets inside `cleaned`.
                leading_ws = len(cleaned[char_start:char_end]) - len(
                    cleaned[char_start:char_end].lstrip()
                )
                exact_start = char_start + leading_ws
                exact_end = exact_start + len(candidate)
                results.append((candidate, exact_start, exact_end, actual_tokens))

            if end_idx >= n_tokens:
                break

            next_start = end_idx - self.chunk_overlap
            if next_start <= start_idx:
                next_start = start_idx + 1
            start_idx = next_start

        return results

    @staticmethod
    def _merged_metadata(
        segments: Sequence[SourceSegment],
    ) -> tuple[int | None, int | None, int | None, int | None, str]:
        """Compute accurate combined source metadata across consecutive packed segments."""
        first = segments[0]
        last = segments[-1]

        if first.page_number is not None:
            return first.page_number, None, None, None, f"Trang {first.page_number}"

        if first.paragraph_number is not None:
            p_start = first.paragraph_number
            p_end = last.paragraph_number if last.paragraph_number is not None else p_start
            loc = f"Đoạn {p_start}" if p_start == p_end else f"Đoạn {p_start}–{p_end}"
            return None, p_start, None, None, loc

        if first.line_start is not None:
            l_start = first.line_start
            l_end = last.line_end if last.line_end is not None else l_start
            loc = f"Dòng {l_start}" if l_start == l_end else f"Dòng {l_start}–{l_end}"
            return None, None, l_start, l_end, loc

        return None, None, None, None, first.source_location

    def _build_chunk(
        self,
        document: Document,
        chunk_index: int,
        text: str,
        token_count: int,
        page_number: int | None,
        paragraph_number: int | None,
        line_start: int | None,
        line_end: int | None,
        source_location: str,
        start_char: int,
        end_char: int,
    ) -> TextChunk:
        """Construct an immutable TextChunk with deterministic chunk ID and hash."""
        return TextChunk(
            chunk_id=f"{document.doc_id}_c{chunk_index:04d}",
            doc_id=document.doc_id,
            doc_name=document.name,
            doc_type=document.doc_type,
            chunk_index=chunk_index,
            text=text,
            token_count=token_count,
            page_number=page_number,
            paragraph_number=paragraph_number,
            line_start=line_start,
            line_end=line_end,
            source_location=source_location,
            start_char=start_char,
            end_char=end_char,
            content_hash=hashlib.sha256(text.encode("utf-8")).hexdigest(),
        )

    def split_document(self, document: Document) -> list[TextChunk]:
        """Split a normalized Document into tokenizer-verified TextChunk objects."""
        if not document.segments:
            return []

        chunks: list[TextChunk] = []
        max_allowed_total = min(
            self.max_seq_length,
            self.chunk_size + self.num_special_tokens,
        )

        # Keep PDF pages strictly isolated so page citations remain exact.
        if document.doc_type == "pdf":
            for seg in document.segments:
                for piece, s_char, e_char, tok_count in self._split_text_with_offsets(seg.text):
                    chunks.append(
                        self._build_chunk(
                            document=document,
                            chunk_index=len(chunks),
                            text=piece,
                            token_count=tok_count,
                            page_number=seg.page_number,
                            paragraph_number=None,
                            line_start=None,
                            line_end=None,
                            source_location=seg.source_location,
                            start_char=s_char,
                            end_char=e_char,
                        )
                    )
            return chunks

        # For DOCX and TXT, pack consecutive short segments while staying within token limits.
        buffer_segments: list[SourceSegment] = []

        def _flush_buffer() -> None:
            if not buffer_segments:
                return
            combined_text = "\n\n".join(s.text for s in buffer_segments).strip()
            if not combined_text:
                buffer_segments.clear()
                return
            tok_count = self.count_tokens(combined_text, include_special_tokens=True)
            page_num, para_num, l_start, l_end, loc = self._merged_metadata(buffer_segments)
            chunks.append(
                self._build_chunk(
                    document=document,
                    chunk_index=len(chunks),
                    text=combined_text,
                    token_count=tok_count,
                    page_number=page_num,
                    paragraph_number=para_num,
                    line_start=l_start,
                    line_end=l_end,
                    source_location=loc,
                    start_char=0,
                    end_char=len(combined_text),
                )
            )
            buffer_segments.clear()

        for seg in document.segments:
            seg_text = seg.text.strip()
            if not seg_text:
                continue

            seg_tokens = self.count_tokens(seg_text, include_special_tokens=True)
            if seg_tokens > max_allowed_total:
                _flush_buffer()
                for piece, s_char, e_char, tok_count in self._split_text_with_offsets(seg_text):
                    chunks.append(
                        self._build_chunk(
                            document=document,
                            chunk_index=len(chunks),
                            text=piece,
                            token_count=tok_count,
                            page_number=seg.page_number,
                            paragraph_number=seg.paragraph_number,
                            line_start=seg.line_start,
                            line_end=seg.line_end,
                            source_location=seg.source_location,
                            start_char=s_char,
                            end_char=e_char,
                        )
                    )
                continue

            if not buffer_segments:
                buffer_segments.append(seg)
                continue

            candidate_text = "\n\n".join([*(s.text for s in buffer_segments), seg_text])
            candidate_tokens = self.count_tokens(candidate_text, include_special_tokens=True)
            if candidate_tokens <= max_allowed_total:
                buffer_segments.append(seg)
            else:
                _flush_buffer()
                buffer_segments.append(seg)

        _flush_buffer()
        return chunks

    def split_documents(self, documents: Sequence[Document]) -> list[TextChunk]:
        """Split a sequence of documents while preserving each document's boundaries."""
        all_chunks: list[TextChunk] = []
        for doc in documents:
            all_chunks.extend(self.split_document(doc))
        return all_chunks

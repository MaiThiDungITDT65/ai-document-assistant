"""Document validation, extraction, and Vietnamese Unicode normalization."""

from __future__ import annotations

import hashlib
import io
import re
import unicodedata
from pathlib import Path

import docx
import pymupdf

from src.config import SUPPORTED_EXTENSIONS
from src.models import Document, DocumentType, SourceSegment

_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class DocumentLoadError(Exception):
    """Base exception for user-facing document loading failures."""


class UnsupportedFileTypeError(DocumentLoadError):
    """Raised when the uploaded file extension is not supported."""


class FileSizeExceededError(DocumentLoadError):
    """Raised when a file exceeds the configured upload size limit."""


class CorruptedDocumentError(DocumentLoadError):
    """Raised when a file cannot be parsed, is password-protected, or is invalid UTF-8."""


class EmptyDocumentError(DocumentLoadError):
    """Raised when a document contains no extractable text."""


class ImageOnlyPDFError(EmptyDocumentError):
    """Raised when a PDF contains embedded images without extractable text."""


class DuplicateDocumentError(DocumentLoadError):
    """Raised when a document's normalized content matches an already indexed document."""


def normalize_text(text: str) -> str:
    """Normalize text to Unicode NFC and clean whitespace while preserving Vietnamese diacritics."""
    if not text:
        return ""

    normalized = unicodedata.normalize("NFC", text)
    normalized = normalized.replace("\ufeff", "").replace("\r\n", "\n").replace("\r", "\n")

    # Strip non-printable control characters except newline and tab.
    cleaned_chars = [
        ch
        for ch in normalized
        if ch in ("\n", "\t") or unicodedata.category(ch) not in ("Cc", "Cf")
    ]
    cleaned = "".join(cleaned_chars)
    cleaned = _HORIZONTAL_WS_RE.sub(" ", cleaned)
    lines = [line.strip() for line in cleaned.split("\n")]
    joined = "\n".join(lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def _validate_filename_and_size(
    filename: str,
    data: bytes,
    max_upload_size_mb: int,
) -> tuple[str, DocumentType]:
    """Validate file name, extension, non-empty payload, and size limit."""
    safe_name = Path(filename).name.strip()
    if not safe_name:
        raise CorruptedDocumentError("Tên tệp tài liệu không hợp lệ.")

    suffix = Path(safe_name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported_str = ", ".join(SUPPORTED_EXTENSIONS)
        raise UnsupportedFileTypeError(
            f"Định dạng tệp '{suffix or '(không có phần mở rộng)'}' chưa được hỗ trợ cho '{safe_name}'. "
            f"Hệ thống chỉ hỗ trợ: {supported_str}."
        )

    if not data:
        raise EmptyDocumentError(f"Tệp '{safe_name}' đang rỗng (0 byte).")

    max_bytes = max_upload_size_mb * 1024 * 1024
    if len(data) > max_bytes:
        actual_mb = len(data) / (1024 * 1024)
        raise FileSizeExceededError(
            f"Tệp '{safe_name}' có dung lượng {actual_mb:.2f} MB, "
            f"vượt quá giới hạn cho phép {max_upload_size_mb} MB."
        )

    doc_type: DocumentType = suffix.lstrip(".")  # type: ignore[assignment]
    return safe_name, doc_type


def _extract_pdf_segments(
    filename: str,
    data: bytes,
) -> tuple[tuple[SourceSegment, ...], int]:
    """Extract per-page normalized text segments from a PDF byte payload."""
    try:
        pdf_doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise CorruptedDocumentError(
            f"Không thể đọc tệp PDF '{filename}'. Tệp có thể bị hỏng hoặc không đúng định dạng."
        ) from exc

    segments: list[SourceSegment] = []
    has_images = False

    try:
        if pdf_doc.needs_pass:
            raise CorruptedDocumentError(
                f"Tệp PDF '{filename}' đang được bảo vệ bằng mật khẩu và không thể trích xuất nội dung."
            )

        page_count = len(pdf_doc)
        if page_count == 0:
            raise EmptyDocumentError(f"Tệp PDF '{filename}' không có trang nào.")

        for page_idx in range(page_count):
            page = pdf_doc.load_page(page_idx)
            if not has_images and page.get_images(full=False):
                has_images = True

            page_text = normalize_text(page.get_text("text"))
            if page_text:
                page_num = page_idx + 1
                segments.append(
                    SourceSegment(
                        segment_index=len(segments),
                        text=page_text,
                        page_number=page_num,
                        source_location=f"Trang {page_num}",
                    )
                )
    except DocumentLoadError:
        raise
    except Exception as exc:
        raise CorruptedDocumentError(
            f"Lỗi khi trích xuất nội dung từ tệp PDF '{filename}'."
        ) from exc
    finally:
        pdf_doc.close()

    if not segments:
        if has_images:
            raise ImageOnlyPDFError(
                f"Tệp PDF '{filename}' chỉ chứa hình ảnh/scan và không có lớp văn bản trích xuất được. "
                "Tài liệu dạng ảnh cần công nghệ nhận dạng ký tự quang học (OCR), hiện chưa được hỗ trợ."
            )
        raise EmptyDocumentError(
            f"Tệp PDF '{filename}' không chứa nội dung văn bản nào."
        )

    return tuple(segments), page_count


def _extract_docx_segments(
    filename: str,
    data: bytes,
) -> tuple[tuple[SourceSegment, ...], int]:
    """Extract normalized paragraph segments from a DOCX byte payload without inventing pages."""
    try:
        document = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise CorruptedDocumentError(
            f"Không thể đọc tệp Word '{filename}'. Tệp có thể bị hỏng hoặc không phải định dạng .docx hợp lệ."
        ) from exc

    segments: list[SourceSegment] = []
    try:
        for para in document.paragraphs:
            para_text = normalize_text(para.text)
            if para_text:
                para_num = len(segments) + 1
                segments.append(
                    SourceSegment(
                        segment_index=len(segments),
                        text=para_text,
                        paragraph_number=para_num,
                        source_location=f"Đoạn {para_num}",
                    )
                )

        # Fallback: include non-empty table rows when paragraphs alone carry no text.
        if not segments:
            for table in document.tables:
                for row in table.rows:
                    row_cells = [normalize_text(cell.text) for cell in row.cells]
                    row_text = normalize_text(" | ".join(c for c in row_cells if c))
                    if row_text:
                        para_num = len(segments) + 1
                        segments.append(
                            SourceSegment(
                                segment_index=len(segments),
                                text=row_text,
                                paragraph_number=para_num,
                                source_location=f"Đoạn {para_num}",
                            )
                        )
    except Exception as exc:
        raise CorruptedDocumentError(
            f"Lỗi khi trích xuất đoạn văn từ tệp Word '{filename}'."
        ) from exc

    if not segments:
        raise EmptyDocumentError(
            f"Tệp Word '{filename}' không chứa nội dung văn bản nào."
        )

    return tuple(segments), len(segments)


def _extract_txt_segments(
    filename: str,
    data: bytes,
) -> tuple[tuple[SourceSegment, ...], int]:
    """Extract normalized line-grouped segments from a UTF-8 TXT payload."""
    try:
        decoded = data.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CorruptedDocumentError(
            f"Không thể giải mã tệp văn bản '{filename}' theo chuẩn UTF-8. "
            "Vui lòng chuyển đổi tệp sang mã hóa UTF-8 trước khi tải lên."
        ) from exc

    decoded = unicodedata.normalize("NFC", decoded).replace("\r\n", "\n").replace("\r", "\n")
    raw_lines = decoded.split("\n")

    segments: list[SourceSegment] = []
    buffer_lines: list[str] = []
    block_start: int | None = None

    def _flush_block(end_line: int) -> None:
        nonlocal buffer_lines, block_start
        if not buffer_lines or block_start is None:
            buffer_lines = []
            block_start = None
            return
        block_text = normalize_text("\n".join(buffer_lines))
        if block_text:
            loc = (
                f"Dòng {block_start}"
                if block_start == end_line
                else f"Dòng {block_start}–{end_line}"
            )
            segments.append(
                SourceSegment(
                    segment_index=len(segments),
                    text=block_text,
                    line_start=block_start,
                    line_end=end_line,
                    source_location=loc,
                )
            )
        buffer_lines = []
        block_start = None

    for idx, raw_line in enumerate(raw_lines, start=1):
        cleaned_line = normalize_text(raw_line)
        if cleaned_line:
            if block_start is None:
                block_start = idx
            buffer_lines.append(cleaned_line)
        elif buffer_lines:
            _flush_block(idx - 1)

    if buffer_lines:
        _flush_block(len(raw_lines))

    if not segments:
        raise EmptyDocumentError(
            f"Tệp văn bản '{filename}' không chứa nội dung văn bản nào."
        )

    return tuple(segments), len(raw_lines)


def load_document_from_bytes(
    filename: str,
    data: bytes,
    *,
    max_upload_size_mb: int = 20,
    existing_hashes: set[str] | None = None,
) -> Document:
    """Validate, extract, normalize, and hash a document directly from memory bytes."""
    safe_name, doc_type = _validate_filename_and_size(filename, data, max_upload_size_mb)

    page_count: int | None = None
    paragraph_count: int | None = None
    line_count: int | None = None

    if doc_type == "pdf":
        segments, page_count = _extract_pdf_segments(safe_name, data)
    elif doc_type == "docx":
        segments, paragraph_count = _extract_docx_segments(safe_name, data)
    elif doc_type == "txt":
        segments, line_count = _extract_txt_segments(safe_name, data)
    else:
        raise UnsupportedFileTypeError(f"Định dạng '{doc_type}' không được hỗ trợ.")

    canonical_text = "\n\n".join(segment.text for segment in segments)
    content_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()

    if existing_hashes is not None and content_hash in existing_hashes:
        raise DuplicateDocumentError(
            f"Tài liệu '{safe_name}' có nội dung trùng lặp với một tài liệu đã được nạp trước đó."
        )

    doc_id = f"doc_{content_hash[:12]}"
    return Document(
        doc_id=doc_id,
        name=safe_name,
        doc_type=doc_type,
        content_hash=content_hash,
        size_bytes=len(data),
        segments=segments,
        page_count=page_count,
        paragraph_count=paragraph_count,
        line_count=line_count,
    )


def load_document(
    file_path: Path | str,
    *,
    max_upload_size_mb: int = 20,
    existing_hashes: set[str] | None = None,
) -> Document:
    """Load and process a document from a local filesystem path."""
    path = Path(file_path)
    if not path.is_file():
        raise CorruptedDocumentError(f"Không tìm thấy tệp tài liệu '{path.name}'.")

    try:
        data = path.read_bytes()
    except OSError as exc:
        raise CorruptedDocumentError(
            f"Không thể đọc tệp '{path.name}' từ đĩa."
        ) from exc

    return load_document_from_bytes(
        path.name,
        data,
        max_upload_size_mb=max_upload_size_mb,
        existing_hashes=existing_hashes,
    )

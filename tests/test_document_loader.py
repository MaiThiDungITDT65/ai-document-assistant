"""Unit tests for Phase 2 document loading, validation, and normalization."""

from __future__ import annotations

import unicodedata
from pathlib import Path

import pytest

from src.document_loader import (
    CorruptedDocumentError,
    DuplicateDocumentError,
    EmptyDocumentError,
    FileSizeExceededError,
    ImageOnlyPDFError,
    UnsupportedFileTypeError,
    load_document,
    load_document_from_bytes,
    normalize_text,
)
from tests.conftest import (
    create_docx_bytes,
    create_image_only_pdf_bytes,
    create_vietnamese_pdf_bytes,
)


def test_normalize_text_preserves_vietnamese_nfc_and_cleans_whitespace() -> None:
    """Decomposed NFD Vietnamese text must normalize cleanly to NFC."""
    raw_nfd = unicodedata.normalize(
        "NFD",
        "\ufeff  Quy định   mượn   sách  \r\n\r\n\r\n  tại thư viện trường đại học.  ",
    )
    normalized = normalize_text(raw_nfd)
    expected = unicodedata.normalize(
        "NFC",
        "Quy định mượn sách\n\ntại thư viện trường đại học.",
    )
    assert normalized == expected
    assert unicodedata.is_normalized("NFC", normalized)


def test_pdf_extraction_preserves_page_metadata_and_vietnamese(tmp_path: Path) -> None:
    """Extract multi-page PDF with accurate page numbers and Vietnamese diacritics."""
    pages = [
        "Tài liệu giả lập: Sinh viên được mượn tối đa 5 cuốn giáo trình trong 14 ngày.",
        "Trang hai: Thời hạn gia hạn sách trực tuyến là 7 ngày làm việc.",
    ]
    pdf_path = tmp_path / "library_rules.pdf"
    pdf_path.write_bytes(create_vietnamese_pdf_bytes(pages))

    doc = load_document(pdf_path)

    assert doc.doc_type == "pdf"
    assert doc.name == "library_rules.pdf"
    assert doc.page_count == 2
    assert doc.paragraph_count is None
    assert doc.line_count is None
    assert len(doc.segments) == 2
    assert doc.segments[0].page_number == 1
    assert doc.segments[0].source_location == "Trang 1"
    assert "tối đa 5 cuốn giáo trình" in doc.segments[0].text
    assert doc.segments[1].page_number == 2
    assert doc.segments[1].source_location == "Trang 2"
    assert "gia hạn sách trực tuyến" in doc.segments[1].text


def test_docx_extraction_preserves_paragraph_metadata_without_pages() -> None:
    """Extract DOCX paragraphs with Đoạn metadata and no fabricated page numbers."""
    paragraphs = [
        "Tài liệu giả lập: Học bổng khuyến khích học tập yêu cầu điểm trung bình từ 3.20.",
        "",
        "Hồ sơ xét học bổng gồm bảng điểm tích lũy và minh chứng hoạt động.",
    ]
    payload = create_docx_bytes(paragraphs)
    doc = load_document_from_bytes("scholarship.docx", payload)

    assert doc.doc_type == "docx"
    assert doc.page_count is None
    assert doc.paragraph_count == 2
    assert len(doc.segments) == 2
    assert doc.segments[0].page_number is None
    assert doc.segments[0].paragraph_number == 1
    assert doc.segments[0].source_location == "Đoạn 1"
    assert doc.segments[1].paragraph_number == 2
    assert doc.segments[1].source_location == "Đoạn 2"
    assert "điểm trung bình từ 3.20" in doc.segments[0].text


def test_txt_utf8_extraction_preserves_line_metadata_without_pages() -> None:
    """Extract UTF-8 TXT line blocks with exact line ranges and no page numbers."""
    txt_content = (
        "Tài liệu giả lập: Quy trình đăng ký học phần.\n"
        "Sinh viên đăng ký tín chỉ theo lịch phân đợt.\n"
        "\n"
        "Tối thiểu 14 tín chỉ mỗi học kỳ chính.\n"
    ).encode("utf-8")

    doc = load_document_from_bytes("course_registration.txt", txt_content)

    assert doc.doc_type == "txt"
    assert doc.page_count is None
    assert doc.paragraph_count is None
    assert doc.line_count == 5
    assert len(doc.segments) == 2
    assert doc.segments[0].page_number is None
    assert doc.segments[0].line_start == 1
    assert doc.segments[0].line_end == 2
    assert doc.segments[0].source_location == "Dòng 1–2"
    assert doc.segments[1].line_start == 4
    assert doc.segments[1].line_end == 4
    assert doc.segments[1].source_location == "Dòng 4"


def test_duplicate_document_detection_and_stable_id() -> None:
    """Identical normalized content produces stable doc_id and triggers DuplicateDocumentError."""
    payload = "Sinh viên câu lạc bộ AI sinh hoạt vào thứ Sáu hằng tuần.".encode("utf-8")
    doc1 = load_document_from_bytes("club_a.txt", payload)
    doc2 = load_document_from_bytes("club_b.txt", payload)

    assert doc1.content_hash == doc2.content_hash
    assert doc1.doc_id == doc2.doc_id

    with pytest.raises(DuplicateDocumentError, match="trùng lặp"):
        load_document_from_bytes(
            "club_duplicate.txt",
            payload,
            existing_hashes={doc1.content_hash},
        )


def test_image_only_pdf_raises_vietnamese_ocr_error() -> None:
    """Image-only PDFs must raise ImageOnlyPDFError explaining OCR requirement."""
    payload = create_image_only_pdf_bytes()
    with pytest.raises(ImageOnlyPDFError, match="OCR"):
        load_document_from_bytes("scanned_only.pdf", payload)


def test_empty_malformed_unsupported_and_oversized_files() -> None:
    """Verify Vietnamese errors for empty, malformed, unsupported, and oversized files."""
    with pytest.raises(UnsupportedFileTypeError, match="chưa được hỗ trợ"):
        load_document_from_bytes("notes.xlsx", b"dummy")

    with pytest.raises(EmptyDocumentError, match="rỗng"):
        load_document_from_bytes("empty.txt", b"")

    with pytest.raises(EmptyDocumentError, match="không chứa nội dung"):
        load_document_from_bytes("whitespace.txt", b"   \n\n  ")

    with pytest.raises(EmptyDocumentError, match="không chứa nội dung"):
        load_document_from_bytes("empty.docx", create_docx_bytes(["   ", ""]))

    with pytest.raises(CorruptedDocumentError, match="PDF"):
        load_document_from_bytes("broken.pdf", b"%PDF-not-valid-content")

    with pytest.raises(CorruptedDocumentError, match="Word"):
        load_document_from_bytes("broken.docx", b"not-a-zip-docx")

    with pytest.raises(CorruptedDocumentError, match="UTF-8"):
        load_document_from_bytes("latin1.txt", b"\xff\xfe\x80\x81")

    oversized = b"a" * (2 * 1024 * 1024)
    with pytest.raises(FileSizeExceededError, match="vượt quá giới hạn"):
        load_document_from_bytes("big.txt", oversized, max_upload_size_mb=1)


def test_password_protected_pdf_raises_corrupted_error() -> None:
    """Password-protected PDFs must raise CorruptedDocumentError in Vietnamese."""
    import pymupdf

    pdf = pymupdf.open()
    try:
        page = pdf.new_page()
        page.insert_text((72, 72), "Protected content")
        encrypted_bytes = pdf.tobytes(
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw="owner-secret",
            user_pw="user-secret",
        )
    finally:
        pdf.close()

    with pytest.raises(CorruptedDocumentError, match="mật khẩu"):
        load_document_from_bytes("locked.pdf", encrypted_bytes)

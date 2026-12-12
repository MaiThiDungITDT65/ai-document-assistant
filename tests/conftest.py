"""Shared pytest fixtures and lightweight document fixture builders."""

from __future__ import annotations

import io
from pathlib import Path

import docx
import pymupdf
import pytest

from src.embeddings import EmbeddingService


def _find_unicode_font() -> str | None:
    """Locate a standard Windows TrueType font supporting Vietnamese diacritics."""
    candidates = (
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/segoeui.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
    )
    for font_path in candidates:
        if font_path.is_file():
            return str(font_path)
    return None


def create_vietnamese_pdf_bytes(pages: list[str]) -> bytes:
    """Create a multi-page extractable PDF byte payload with Vietnamese text."""
    font_file = _find_unicode_font()
    pdf_doc = pymupdf.open()
    try:
        for page_text in pages:
            page = pdf_doc.new_page(width=595, height=842)
            rect = pymupdf.Rect(50, 50, 545, 792)
            if font_file is not None:
                page.insert_font(fontname="vnfont", fontfile=font_file)
                page.insert_textbox(rect, page_text, fontname="vnfont", fontsize=11)
            else:
                page.insert_htmlbox(rect, f"<p>{page_text}</p>")
        return pdf_doc.tobytes()
    finally:
        pdf_doc.close()


def create_image_only_pdf_bytes() -> bytes:
    """Create a PDF containing an embedded raster image and zero extractable text."""
    pdf_doc = pymupdf.open()
    try:
        page = pdf_doc.new_page(width=200, height=200)
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 32, 32), False)
        pixmap.set_rect(pixmap.irect, (20, 80, 180))
        page.insert_image(pymupdf.Rect(20, 20, 120, 120), pixmap=pixmap)
        return pdf_doc.tobytes()
    finally:
        pdf_doc.close()


def create_docx_bytes(paragraphs: list[str]) -> bytes:
    """Create an in-memory DOCX payload from a list of paragraphs."""
    document = docx.Document()
    for para in paragraphs:
        document.add_paragraph(para)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


@pytest.fixture(scope="session")
def cached_embedding_service() -> EmbeddingService:
    """Load the cached CPU MiniLM embedding service once per pytest session."""
    return EmbeddingService(local_files_only=True)

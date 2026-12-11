"""Regression tests for cross-platform PDF loading in P5."""
import pytest

pymupdf = pytest.importorskip("pymupdf")

from p5.content import load_document_pages


def test_load_document_pages_renders_pdf(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=300, height=200)
    page.insert_text((40, 60), "PDF loading works")
    doc.save(pdf_path)
    doc.close()

    pages = load_document_pages(str(pdf_path), 640, 360)

    assert len(pages) == 1
    assert pages[0].shape == (360, 640, 3)

"""Ekstraksi teks PDF per halaman (PyMuPDF) dan pembersihan teks."""
from __future__ import annotations

import re
from pathlib import Path


class PDFError(ValueError):
    """PDF tidak valid, rusak, terenkripsi, atau tidak memiliki teks."""


def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\x0c", "\n")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)       # sambung kata yang terpotong di akhir baris
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_pdf_bytes(data: bytes) -> bool:
    return data[:5] == b"%PDF-"


def extract_pages(path: Path) -> list[tuple[int, str]]:
    """Kembalikan [(nomor_halaman, teks)] untuk halaman yang memiliki teks."""
    import pymupdf

    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # noqa: BLE001
        raise PDFError(f"PDF tidak dapat dibuka: {exc}") from exc
    try:
        if doc.needs_pass:
            raise PDFError("PDF terenkripsi/berpassword.")
        pages = []
        for i, page in enumerate(doc, start=1):
            text = clean_text(page.get_text("text"))
            if text:
                pages.append((i, text))
    finally:
        doc.close()
    if not pages:
        raise PDFError("PDF tidak berisi teks yang dapat diekstrak (kemungkinan hasil scan/gambar).")
    return pages


def page_count(path: Path) -> int:
    import pymupdf

    with pymupdf.open(str(path)) as doc:
        return doc.page_count

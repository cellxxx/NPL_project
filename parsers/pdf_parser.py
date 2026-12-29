"""Парсер текстового PDF (PyMuPDF). Блоки получают номер страницы; OCR сканов не поддерживается."""

from __future__ import annotations

import re
from pathlib import Path

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24.3
except ImportError:  # pragma: no cover
    import fitz  # type: ignore[no-redef]

from schemas.models import Block, Document, DocumentRole


class ScannedPdfError(ValueError):
    """В PDF нет текстового слоя (скан) — OCR вне границ MVP."""


def parse_pdf(path: Path, role: DocumentRole, doc_id: str) -> Document:
    path = Path(path)
    blocks: list[Block] = []
    with fitz.open(str(path)) as pdf:
        page_count = pdf.page_count
        for page_index, page in enumerate(pdf, start=1):
            counter = 0
            # blocks: (x0, y0, x1, y1, text, block_no, block_type); тип 0 — текст
            raw_blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1], 1), b[0]))
            for raw in raw_blocks:
                if raw[6] != 0:
                    continue
                text = re.sub(r"\s+", " ", raw[4]).strip()
                if not text:
                    continue
                counter += 1
                blocks.append(
                    Block(
                        block_id=f"pg{page_index}b{counter}",
                        text=text,
                        page=page_index,
                        kind="paragraph",
                    )
                )
    if not blocks:
        raise ScannedPdfError(f"В файле {path.name} нет текстового слоя (похоже на скан); OCR не поддерживается")
    return Document(
        doc_id=doc_id,
        role=role,
        name=path.name,
        blocks=blocks,
        properties={"format": "pdf", "page_count": page_count},
    )

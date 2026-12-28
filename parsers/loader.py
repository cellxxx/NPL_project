"""Единая точка загрузки документов: выбирает парсер по расширению файла."""

from __future__ import annotations

from pathlib import Path

from schemas.models import Document, DocumentRole

from .docx_parser import parse_docx
from .pdf_parser import parse_pdf
from .txt_parser import parse_txt


class UnsupportedFormatError(ValueError):
    """Формат файла не поддерживается."""


_PARSERS = {
    ".docx": parse_docx,
    ".pdf": parse_pdf,
    ".txt": parse_txt,
}


def load_document(path: Path | str, role: DocumentRole, doc_id: str | None = None) -> Document:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Файл не найден: {path}")
    parser = _PARSERS.get(path.suffix.lower())
    if parser is None:
        supported = ", ".join(sorted(_PARSERS))
        raise UnsupportedFormatError(f"Формат {path.suffix or '(без расширения)'} не поддерживается (доступны: {supported})")
    return parser(path, role, doc_id or role)

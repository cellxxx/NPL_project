from pathlib import Path

from schemas.models import Document, DocumentRole


def parse_docx(path: Path, role: DocumentRole, doc_id: str) -> Document:
    raise NotImplementedError("Implement DOCX parsing with stable block IDs")

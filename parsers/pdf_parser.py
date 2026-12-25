from pathlib import Path

from schemas.models import Document, DocumentRole


def parse_pdf(path: Path, role: DocumentRole, doc_id: str) -> Document:
    raise NotImplementedError("Implement text PDF parsing with page references")

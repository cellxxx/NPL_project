"""Парсер простого текста (например, замечаний руководителя): один блок на непустую строку."""

from __future__ import annotations

from pathlib import Path

from schemas.models import Block, Document, DocumentRole


def parse_txt(path: Path, role: DocumentRole, doc_id: str) -> Document:
    path = Path(path)
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="replace")
    blocks = [
        Block(block_id=f"l{number}", text=line.strip(), kind="paragraph")
        for number, line in enumerate(text.splitlines(), start=1)
        if line.strip()
    ]
    return Document(doc_id=doc_id, role=role, name=path.name, blocks=blocks, properties={"format": "txt"})

"""Deterministic passage boundaries with offsets into the original text."""
from dataclasses import dataclass
from hashlib import sha256
import json
import re


@dataclass(frozen=True)
class Chunk:
    document_id: str
    document_name: str
    chunk_id: str
    start: int
    end: int
    text: str


def split_document(name: str, text: str, size: int = 1400, overlap: int = 200) -> list[Chunk]:
    """Use character limits, preferring whitespace even for long unbroken input."""
    if not name.strip() or not text.strip():
        raise ValueError("Document name and content are required.")
    if not 0 <= overlap < size:
        raise ValueError("Overlap must be nonnegative and smaller than chunk size.")
    name = name.strip()
    identity = json.dumps([name, text], ensure_ascii=False).encode()
    document_id = sha256(identity).hexdigest()
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            lower = start + max(size * 3 // 4, overlap + 1)
            for boundary in re.finditer(r'\s+', text[lower:end]):
                end = lower + boundary.end()
        if text[start:end].strip():
            chunk_id = f"{document_id}:{start}:{end}"
            chunks.append(Chunk(document_id, name, chunk_id, start, end, text[start:end]))
        if end == len(text):
            break
        start = end - overlap
    return chunks

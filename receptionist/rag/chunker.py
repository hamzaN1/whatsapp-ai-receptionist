"""Heading-aware Markdown chunking.

Each chunk carries its heading path ("Services and prices > Teeth whitening") in the
embedded text. Short FAQ-style sections then retrieve well even when the body alone
doesn't repeat the topic words.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True)
class Chunk:
    id: str
    source: str
    heading: str
    text: str

    @property
    def embed_text(self) -> str:
        return f"{self.heading}\n{self.text}" if self.heading else self.text


def _split_long(body: str, max_chars: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        if current and len(current) + len(para) + 2 > max_chars:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def chunk_markdown(text: str, source: str, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    path: list[str] = []
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        body.clear()
        if not content or content.startswith(">") and "\n" not in content:
            return  # skip empty sections and lone blockquote notes
        heading = " > ".join(path)
        for piece in _split_long(content, max_chars):
            digest = hashlib.sha1(f"{source}|{heading}|{piece}".encode()).hexdigest()[:12]
            chunks.append(Chunk(id=digest, source=source, heading=heading, text=piece))

    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            flush()
            level = len(m.group(1))
            path[:] = path[: level - 1] + [m.group(2).strip()]
        else:
            body.append(line)
    flush()
    return chunks


def load_knowledge(directory: Path, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    for file in sorted(Path(directory).glob("*.md")):
        chunks.extend(chunk_markdown(file.read_text(encoding="utf-8"), file.name, max_chars))
    return chunks

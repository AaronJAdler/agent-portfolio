"""Split repository files into retrieval-sized chunks."""

import re
from dataclasses import dataclass

_BLANK_LINES = re.compile(r"\n\s*\n")


@dataclass(frozen=True)
class Chunk:
    repo: str
    path: str
    chunk_index: int
    content: str
    url: str

    @property
    def embedding_text(self) -> str:
        """Text sent to the embedder: the location is part of the signal."""
        return f"{self.repo}/{self.path}\n{self.content}"


def split_text(text: str, max_chars: int = 1200) -> list[str]:
    """Pack paragraphs (blank-line separated blocks) into chunks of at most max_chars.

    Blocks longer than max_chars are split on line boundaries, and single lines
    longer than max_chars are hard-wrapped, so no chunk ever exceeds the limit.
    """
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    pieces: list[str] = []
    for block in _BLANK_LINES.split(text):
        block = block.strip("\n")
        if not block.strip():
            continue
        if len(block) <= max_chars:
            pieces.append(block)
            continue
        current = ""
        for line in block.split("\n"):
            while len(line) > max_chars:
                if current:
                    pieces.append(current)
                    current = ""
                pieces.append(line[:max_chars])
                line = line[max_chars:]
            candidate = f"{current}\n{line}" if current else line
            if len(candidate) > max_chars:
                pieces.append(current)
                current = line
            else:
                current = candidate
        if current:
            pieces.append(current)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) > max_chars and current:
            chunks.append(current)
            current = piece
        else:
            current = candidate
    if current:
        chunks.append(current)
    return chunks


def chunk_file(repo: str, path: str, text: str, url: str, max_chars: int = 1200) -> list[Chunk]:
    return [
        Chunk(repo=repo, path=path, chunk_index=i, content=content, url=url)
        for i, content in enumerate(split_text(text, max_chars))
    ]

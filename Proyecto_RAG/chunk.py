"""
Utilities for splitting documents into overlapping word chunks.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str

    @property
    def word_count(self) -> int:
        return len(self.text.split())


def chunk_text(text: str, chunk_size: int = 300, overlap: int = 60) -> list[Chunk]:
    """
    Split text into chunks of whole words with configurable overlap.

    Args:
        text: Original document text.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of words shared between consecutive chunks.

    Returns:
        A list of Chunk objects.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    words = text.split()

    if not words:
        return []

    step = chunk_size - overlap

    chunks = []
    start = 0
    index = 0

    while start < len(words):
        window = words[start : start + chunk_size]

        chunks.append(Chunk(index=index, text=" ".join(window)))

        if start + chunk_size >= len(words):
            break

        start += step
        index += 1

    return chunks

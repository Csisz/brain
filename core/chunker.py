"""
Smart chunker — splits text into overlapping chunks
while respecting sentence and paragraph boundaries.
"""
import re
from dataclasses import dataclass
from typing import List

from config.settings import settings


@dataclass
class Chunk:
    text: str
    index: int          # chunk index within the document
    total: int          # total chunks for this document
    char_start: int
    char_end: int


def _split_sentences(text: str) -> List[str]:
    """Basic sentence splitter that handles common abbreviations."""
    text = text.strip()
    # Split on sentence-ending punctuation followed by whitespace + capital
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z\"\'])', text)
    return [s.strip() for s in sentences if s.strip()]


def chunk_text(
    text: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[Chunk]:
    """
    Splits text into chunks of ~chunk_size characters with overlap.
    Tries to break on paragraph > sentence > word boundaries.
    """
    chunk_size = chunk_size or settings.chunk_size
    chunk_overlap = chunk_overlap or settings.chunk_overlap

    if not text or not text.strip():
        return []

    # Normalize whitespace but preserve paragraph breaks
    text = re.sub(r'\r\n', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = text.strip()

    if len(text) <= chunk_size:
        return [Chunk(text=text, index=0, total=1, char_start=0, char_end=len(text))]

    # Split into paragraphs first
    paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]

    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        # If paragraph alone exceeds chunk_size, split by sentences
        if len(para) > chunk_size:
            sentences = _split_sentences(para)
            for sent in sentences:
                if len(current) + len(sent) + 1 <= chunk_size:
                    current = (current + " " + sent).strip()
                else:
                    if current:
                        chunks.append(current)
                    # Sentence itself too long — hard split
                    if len(sent) > chunk_size:
                        words = sent.split()
                        buf = ""
                        for word in words:
                            if len(buf) + len(word) + 1 <= chunk_size:
                                buf = (buf + " " + word).strip()
                            else:
                                if buf:
                                    chunks.append(buf)
                                buf = word
                        if buf:
                            current = buf
                        else:
                            current = ""
                    else:
                        current = sent
        else:
            if len(current) + len(para) + 2 <= chunk_size:
                current = (current + "\n\n" + para).strip()
            else:
                if current:
                    chunks.append(current)
                current = para

    if current:
        chunks.append(current)

    # Apply overlap by prepending tail of previous chunk
    overlapped: List[str] = []
    for i, chunk in enumerate(chunks):
        if i > 0 and chunk_overlap > 0:
            prev = chunks[i - 1]
            overlap_text = prev[-chunk_overlap:].strip()
            # Don't start mid-word
            space_idx = overlap_text.find(' ')
            if space_idx > 0:
                overlap_text = overlap_text[space_idx:].strip()
            chunk = overlap_text + " " + chunk
        overlapped.append(chunk.strip())

    # Build Chunk objects with positions
    result = []
    pos = 0
    for i, c in enumerate(overlapped):
        start = text.find(c[:50], max(0, pos - 10))
        if start == -1:
            start = pos
        end = min(start + len(c), len(text))
        result.append(Chunk(text=c, index=i, total=len(overlapped), char_start=start, char_end=end))
        pos = end

    return result

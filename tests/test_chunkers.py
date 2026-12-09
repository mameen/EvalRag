from pathlib import Path

from evalragkit.chunkers.token import TokenChunker
from evalragkit.core.types import Document


def test_token_chunker_splits():
    doc = Document(path=Path("test.txt"), text="token " * 2500, metadata={})
    chunker = TokenChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.chunk(doc)
    assert len(chunks) >= 3
    assert all(c.source == "test.txt" for c in chunks)


def test_token_chunker_overlap():
    doc = Document(path=Path("test.txt"), text="word " * 500, metadata={})
    chunker = TokenChunker(chunk_size=100, chunk_overlap=20)
    chunks = chunker.chunk(doc)
    assert len(chunks) > 1
    for i in range(1, len(chunks)):
        assert chunks[i].metadata["start"] < chunks[i - 1].metadata["end"]


def test_token_chunker_uses_tokens_not_characters():
    doc = Document(path=Path("test.txt"), text="hello world " * 100, metadata={})
    chunker = TokenChunker(chunk_size=10, chunk_overlap=2)
    chunks = chunker.chunk(doc)
    assert chunks[0].metadata["end"] == 10
    assert chunks[1].metadata["start"] == 8
    assert len(chunks[0].text) != 10


def test_token_chunker_rejects_invalid_window():
    doc = Document(path=Path("test.txt"), text="hello", metadata={})
    for chunk_size, overlap in [(0, 0), (10, -1), (10, 10)]:
        try:
            TokenChunker(chunk_size=chunk_size, chunk_overlap=overlap)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid token window was accepted")

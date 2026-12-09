"""Token-based text chunking."""

from __future__ import annotations

import tiktoken

from evalragkit.core.types import Chunk, Document


class TokenChunker:
    """Split text into tokenizer-defined chunks with token overlap."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, encoding_name: str = "cl100k_base"):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size")
        self._chunk_size = chunk_size
        self._chunk_overlap = chunk_overlap
        self._encoding = tiktoken.get_encoding(encoding_name)

    def chunk(self, document: Document) -> list[Chunk]:
        tokens = self._encoding.encode(document.text)
        chunks = []
        start_token = 0
        index = 0

        while start_token < len(tokens):
            end_token = min(start_token + self._chunk_size, len(tokens))
            chunk_text = self._encoding.decode(tokens[start_token:end_token])
            if chunk_text.strip():
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        index=index,
                        source=document.name,
                        metadata={"start": start_token, "end": end_token},
                    )
                )
                index += 1
            start_token += self._chunk_size - self._chunk_overlap

        return chunks

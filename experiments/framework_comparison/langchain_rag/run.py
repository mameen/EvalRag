#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate semantic retrieval through LangChain's vector-store/retriever APIs."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

from evalragkit.chunkers.token import TokenChunker
from evalragkit.core.types import Document as EvalDocument
from framework_comparison.common import evaluate, load_inputs, write_report


def main() -> None:
    text, dataset = load_inputs()
    source = EvalDocument(path=Path("knowledge_base.txt"), text=text, metadata={})
    chunks = TokenChunker(chunk_size=500, chunk_overlap=80).chunk(source)
    documents = [Document(page_content=c.text, metadata={"source": c.source, "index": c.index}) for c in chunks]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = Chroma(collection_name="evalrag_langchain", embedding_function=embeddings)
    store.add_documents(documents)
    retriever = store.as_retriever(search_kwargs={"k": 5})
    result = evaluate("LangChain Vector Retriever", dataset, retriever.invoke)
    write_report(result, Path(__file__).parent / "reports", "LangChain")
    print("LangChain report generated")


if __name__ == "__main__":
    main()

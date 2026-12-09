#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Evaluate retrieval invoked through a real LangGraph state graph."""

from pathlib import Path
import sys
from typing import TypedDict

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from evalragkit.chunkers.token import TokenChunker
from evalragkit.core.types import Document as EvalDocument
from framework_comparison.common import evaluate, load_inputs, write_report


class RetrievalState(TypedDict):
    question: str
    documents: list[Document]


def main() -> None:
    text, dataset = load_inputs()
    source = EvalDocument(path=Path("knowledge_base.txt"), text=text, metadata={})
    chunks = TokenChunker(chunk_size=500, chunk_overlap=80).chunk(source)
    documents = [Document(page_content=c.text, metadata={"source": c.source, "index": c.index}) for c in chunks]
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    store = Chroma(collection_name="evalrag_langgraph", embedding_function=embeddings)
    store.add_documents(documents)
    retriever = store.as_retriever(search_kwargs={"k": 5})

    def retrieve(state: RetrievalState) -> RetrievalState:
        return {"question": state["question"], "documents": retriever.invoke(state["question"])}

    graph = StateGraph(RetrievalState)
    graph.add_node("retrieve", retrieve)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", END)
    app = graph.compile()
    result = evaluate("LangGraph Retrieval Workflow", dataset, lambda question: app.invoke({"question": question, "documents": []})["documents"])
    write_report(result, Path(__file__).parent / "reports", "LangGraph")
    print("LangGraph report generated")


if __name__ == "__main__":
    main()

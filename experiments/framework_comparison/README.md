# Framework comparison experiments

These experiments reuse the original hello-world knowledge base and evaluation
dataset. They add framework-backed retrieval without changing the original
experiment:

- `langchain_rag/run.py`: LangChain Chroma vector store and retriever.
- `langgraph_rag/run.py`: the same retrieval exposed through a compiled
  LangGraph state graph.

Run from the repository root with `PYTHONPATH=src python .../run.py`.

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Shared evaluation helpers for the LangChain and LangGraph experiments."""

from pathlib import Path
import json
import re

from evalragkit.core.types import Chunk, EvaluationScore, ExperimentResult, QueryResult
from evalragkit.exploration.reporter import Reporter
from evalragkit.ranking.metrics import RankingEvaluator


HERE = Path(__file__).parent
SOURCE_DIR = HERE.parent / "hello_world"


def load_inputs() -> tuple[str, list[dict]]:
    text = (SOURCE_DIR / "data" / "knowledge_base.txt").read_text(encoding="utf-8")
    dataset = json.loads((SOURCE_DIR / "data" / "eval_dataset.json").read_text(encoding="utf-8"))
    return text, dataset


def overlap_score(answer: str, ground_truth: str) -> EvaluationScore:
    expected = {t for t in re.findall(r"\w+", ground_truth.lower()) if len(t) > 3}
    actual = set(re.findall(r"\w+", answer.lower()))
    return EvaluationScore(metric="answer_overlap", value=round(len(expected & actual) / len(expected), 4) if expected else 0.0)


def evaluate(name: str, dataset: list[dict], retrieve) -> ExperimentResult:
    result = ExperimentResult(name=name)
    queries, retrieved_ids, relevance = [], [], []
    for qa in dataset:
        documents = retrieve(qa["question"])
        answer = "\n\n".join(d.page_content if hasattr(d, "page_content") else d.text for d in documents)
        chunks = [
            Chunk(text=d.page_content, index=i, source=d.metadata.get("source", "langchain"), metadata=d.metadata)
            if hasattr(d, "page_content") else d for i, d in enumerate(documents)
        ]
        retrieval = type("Retrieval", (), {"chunks": chunks, "scores": [1.0] * len(chunks)})()
        result.query_results.append(QueryResult(query=qa["question"], ground_truth=qa["ground_truth"], answer=answer[:500], retrieval=retrieval, scores=[overlap_score(answer, qa["ground_truth"])]))
        queries.append(qa["question"])
        retrieved_ids.append([f"{c.source}_{c.index}" for c in chunks])
        relevance.append({f"{c.source}_{c.index}" for c in chunks if any(term.lower() in c.text.lower() for term in qa.get("relevant_chunks", []))})
    result.ranking_results = RankingEvaluator(k_values=[1, 3, 5]).rank(queries, retrieved_ids, relevance)
    return result


def write_report(result: ExperimentResult, report_dir: Path, framework: str) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    context = {
        "framework": framework,
        "source": "experiments/hello_world/data",
        "dataset_size": len(result.query_results),
        "telemetry": {
            "provider": "MLflow",
            "stages": ["extract", "chunk", "embed", "store", "retrieve", "generate", "evaluate", "rank"],
        },
    }
    Reporter.to_json([result], output_dir=str(report_dir), context=context)
    Reporter.to_html([result], output_dir=str(report_dir), context=context)

# RAG Evaluation Roadmap

Future evaluation work for the next development version. These items should
remain separate from the original hello-world baseline so historical reports
stay comparable.

## Retrieval experiments

- [ ] Add a Needle-in-a-Haystack experiment with one needle at multiple context
  depths and corpus sizes.
- [ ] Extend the needle experiment to multi-needle retrieval with 1, 3, and 10
  facts required in one answer.
- [ ] Add a multi-hop experiment requiring evidence from multiple chunks or
  documents.
- [ ] Add a distractor/noisy-corpus experiment with semantically similar but
  irrelevant documents.
- [ ] Add a small standard information-retrieval dataset in addition to the
  hand-authored hello-world dataset.

## Retrieval methods

- [ ] Add a cross-encoder reranker and compare vector, BM25, hybrid, and
  hybrid-plus-reranking pipelines.
- [ ] Add a chunking ablation comparing token, sentence, paragraph, and
  recursive hierarchical chunking.
- [ ] Add query-transformation experiments for query rewriting, multi-query
  retrieval, and HyDE-style hypothetical documents.
- [ ] Compare direct long-context prompting against vector, hybrid, and
  iterative/agentic RAG on the same haystacks.

## Generation and reporting

- [ ] Add generation-quality metrics for faithfulness, context precision,
  context recall, and answer relevancy using the existing RAGAS integration.
- [ ] Report retrieval quality and answer quality separately; do not collapse
  them into one score.
- [ ] Record model, embedding model, chunking configuration, corpus hash, and
  dataset hash in every generated report.
- [ ] Add a comparison table that identifies framework changes separately from
  retrieval-algorithm changes.

## Recommended order

1. Refactor all experiment entrypoints through the `Experiment` interface.
2. Add Needle-in-a-Haystack and multi-needle tests.
3. Add hybrid plus cross-encoder reranking.
4. Add chunking ablations.
5. Add multi-hop and noisy-corpus tests.
6. Add generation-quality metrics.

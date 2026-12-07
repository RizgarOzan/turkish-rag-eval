# turkish-rag-eval

[![PyPI](https://img.shields.io/pypi/v/turkish-rag-eval)](https://pypi.org/project/turkish-rag-eval/)
[![validate](https://github.com/RizgarOzan/turkish-rag-eval/actions/workflows/validate.yml/badge.svg)](https://github.com/RizgarOzan/turkish-rag-eval/actions/workflows/validate.yml)
[![licence: MIT + CC BY-SA 4.0](https://img.shields.io/badge/licence-MIT%20%2B%20CC%20BY--SA%204.0-blue)](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/NOTICE.md)
[![dataset on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20dataset-RizgarOzan%2Fturkish--rag--eval-yellow)](https://huggingface.co/datasets/RizgarOzan/turkish-rag-eval)

A benchmark and CLI for retrieval in Turkish RAG pipelines. It compares three
chunking strategies, four retrievers and six embedding models on a
hand-labelled Turkish gold set, with confidence intervals and query cost, and
runs the same comparison on your own documents.

```bash
pip install turkish-rag-eval
turkish-rag-eval run --corpus ./belgelerim --gold ./sorular.json --retrievers bm25_nostem bm25_stem5
turkish-rag-eval report
```

That runs the BM25 half on the base install. Drop `--retrievers` after
`pip install 'turkish-rag-eval[all]'` to add the dense and hybrid retrievers.
In a folder corpus, a question's `doc_id` is the file's path relative to the
folder (`diyabet.txt`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/RizgarOzan/turkish-rag-eval/main/docs/media/ask-q034-dark.gif">
  <img alt="turkish-rag-eval ask q034: four retrievers answer one Turkish question side by side; only the hybrid ranking puts the chunk that holds the answer first" src="https://raw.githubusercontent.com/RizgarOzan/turkish-rag-eval/main/docs/media/ask-q034.gif">
</picture>

One question, four retrievers: only the hybrid finds the symptoms section of
the right article ([the transcript](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/docs/usage.md#one-question-at-a-time)).

Contents: [What it found](docs/DETAILS.md#what-it-found) · [Results](#results) ·
[Why not an existing benchmark](docs/DETAILS.md#why-not-an-existing-benchmark) · [Install](docs/DETAILS.md#install) ·
[Commands](docs/DETAILS.md#commands) · [Gold set](docs/DETAILS.md#gold-set) · [Limits](docs/DETAILS.md#limits) · [Contribute](docs/DETAILS.md#contribute)

## Results

58 queries, default embedding model `paraphrase-multilingual-MiniLM-L12-v2`,
CPU only. Intervals are 95% bootstrap over queries; `turkish-rag-eval report`
regenerates this table.

| Chunking | Retriever | nDCG@10 | 95% CI | R@5 | MRR | P95 |
|---|---|---|---|---|---|---|
| **hierarchical** | **hybrid_rrf** | **0.613** | [0.508, 0.716] | 0.690 | 0.559 | 37 ms |
| sentence | hybrid_rrf | 0.558 | [0.453, 0.662] | 0.621 | 0.500 | 27 ms |
| fixed | hybrid_rrf | 0.517 | [0.404, 0.629] | 0.578 | 0.484 | 31 ms |
| sentence | bm25_stem5 | 0.510 | [0.403, 0.621] | 0.638 | 0.462 | 4 ms |
| hierarchical | dense | 0.501 | [0.396, 0.606] | 0.569 | 0.441 | 30 ms |
| hierarchical | bm25_stem5 | 0.494 | [0.386, 0.605] | 0.569 | 0.444 | 8 ms |
| fixed | bm25_stem5 | 0.476 | [0.371, 0.585] | 0.526 | 0.421 | 4 ms |
| sentence | dense | 0.461 | [0.356, 0.567] | 0.552 | 0.410 | 21 ms |
| fixed | dense | 0.446 | [0.341, 0.555] | 0.491 | 0.402 | 25 ms |
| sentence | bm25_nostem | 0.411 | [0.308, 0.515] | 0.483 | 0.356 | 4 ms |
| fixed | bm25_nostem | 0.387 | [0.290, 0.487] | 0.414 | 0.319 | 3 ms |
| hierarchical | bm25_nostem | 0.383 | [0.285, 0.482] | 0.500 | 0.319 | 6 ms |

Everything else measured so far is in
[docs/results.md](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/docs/results.md):
the model leaderboard with paired intervals, groundedness of eight generators,
the stem-length and chunk-size sweeps, reranking, the stress test, int8, GPU
and ONNX timings, and the `serve` load test. Tests rebuild every table there
from the committed files in `results/`.

## Licence

Code MIT ([LICENSE](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/LICENSE)).
Data under `data/` is Turkish Wikipedia, CC BY-SA 4.0
([NOTICE.md](https://github.com/RizgarOzan/turkish-rag-eval/blob/main/NOTICE.md)).

## More

Architecture, design notes, full measurements and everything else: **[docs/DETAILS.md](docs/DETAILS.md)**.

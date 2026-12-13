"""Export the first five distinct articles per question for a document-level CI check."""
import json
from pathlib import Path

from turkish_rag_eval.chunking import chunk_sentence
from turkish_rag_eval.corpus import load_corpus
from turkish_rag_eval.retrieval import SparseRetriever

DATA = Path(__file__).resolve().parents[1] / "data"


def rankings(stem_length=5):
    docs = load_corpus(DATA / "raw/corpus.json").docs
    chunks = [chunk for doc in docs for chunk in chunk_sentence(doc)]
    search = SparseRetriever(chunks, stem_length=stem_length)
    questions = json.loads((DATA / "eval/gold.json").read_text(encoding="utf-8"))
    rows = []
    for item in questions:
        articles = []
        for index, score in search.search(item["question"], len(chunks)):
            if score <= 0:
                break
            article = str(chunks[index]["doc_id"])
            if article not in articles:
                articles.append(article)
            if len(articles) == 5:
                break
        rows.append({"id": item["qid"], "relevant": [str(item["doc_id"])],
                     "retrieved": articles})
    return rows


if __name__ == "__main__":
    print(json.dumps(rankings(), indent=2))

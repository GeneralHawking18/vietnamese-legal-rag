"""Đọc bộ Zalo AI 2021 Legal Text Retrieval (bản GreenNode trên Hugging Face)."""
import json
from collections.abc import Iterator
from pathlib import Path

from src.features.legal_qa.domain.entities import LegalArticle


def _rows(path: Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def load_corpus(path: Path) -> Iterator[LegalArticle]:
    """Đọc corpus.jsonl thành LegalArticle.

    Args:
        path (Path): Đường dẫn corpus.jsonl.

    Yields:
        LegalArticle: Từng điều luật.
    """
    for r in _rows(path):
        yield LegalArticle(id=r["_id"], doc_id=r["_id"].rsplit("+", 1)[0], title=r.get("title", ""), text=r["text"])


def load_queries(path: Path) -> dict[str, str]:
    """Đọc queries.jsonl thành dict qid -> câu hỏi."""
    return {r["_id"]: r["text"] for r in _rows(path)}


def load_qrels(path: Path) -> dict[str, set[str]]:
    """Đọc qrels thành dict qid -> tập mã điều đúng."""
    out: dict[str, set[str]] = {}
    for r in _rows(path):
        if r.get("score", 1) > 0:
            out.setdefault(r["query-id"], set()).add(r["corpus-id"])
    return out

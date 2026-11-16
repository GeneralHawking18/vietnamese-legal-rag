"""Đồ thị trích dẫn giữa các điều luật (dựng bằng regex, không gọi LLM)."""
import json
import re
from collections.abc import Iterable
from pathlib import Path

from src.features.legal_qa.domain.entities import LegalArticle

_ARTICLE = re.compile(r"Điều\s+(\d+)")
_DOCNUM = re.compile(r"(\d{1,4}/\d{4}/[A-Za-zĐđ0-9\-]+)")
_NAMED_OTHER = re.compile(r"^\W*(?:khoản\s+\d+\W*)?(?:của\s+)?(?:Luật|Bộ luật|Pháp lệnh|Hiến pháp)\b")


def extract_references(article: LegalArticle, known: set[str]) -> set[str]:
    """Các điều mà một điều luật dẫn chiếu tới (chỉ giữ điều có trong kho).

    Quy tắc: "Điều N ... <số hiệu văn bản>" trong vòng 80 ký tự → điều N của văn bản đó;
    "Điều N của Luật/Bộ luật ..." không có số hiệu → bỏ qua (không xác định được văn bản);
    còn lại → điều N của chính văn bản này.

    Args:
        article (LegalArticle): Điều nguồn.
        known (set[str]): Mã mọi điều trong kho.

    Returns:
        set[str]: Mã điều đích (không gồm chính nó).
    """
    out: set[str] = set()
    text = f"{article.title}\n{article.text}"
    for m in _ARTICLE.finditer(text):
        n, tail = m.group(1), text[m.end() : m.end() + 80]
        doc = _DOCNUM.search(re.split(r"[;\n]|\.\s", tail)[0])
        if doc:
            target = f"{doc.group(1).lower()}+{n}"
        elif _NAMED_OTHER.match(tail):
            continue
        else:
            target = f"{article.doc_id}+{n}"
        if target in known and target != article.id:
            out.add(target)
    return out


def build_citation_graph(articles: Iterable[LegalArticle]) -> dict[str, list[str]]:
    """Đồ thị vô hướng: mã điều → danh sách điều kề (dẫn chiếu tới hoặc được dẫn chiếu)."""
    arts = list(articles)
    known = {a.id for a in arts}
    adj: dict[str, set[str]] = {}
    for a in arts:
        for t in extract_references(a, known):
            adj.setdefault(a.id, set()).add(t)
            adj.setdefault(t, set()).add(a.id)
    return {k: sorted(v) for k, v in adj.items()}


def save_graph(graph: dict[str, list[str]], path: Path) -> None:
    """Lưu đồ thị ra JSON."""
    Path(path).write_text(json.dumps(graph, ensure_ascii=False), encoding="utf-8")


def load_graph(path: Path) -> dict[str, list[str]]:
    """Đọc đồ thị từ JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))

"""Tách từ tiếng Việt cho BM25 bằng pyvi."""
import re

from pyvi import ViTokenizer

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def vi_tokenize(text: str) -> list[str]:
    """Chữ thường, tách từ ghép (lao_động), bỏ dấu câu.

    Args:
        text (str): Văn bản gốc.

    Returns:
        list[str]: Danh sách token.
    """
    seg = ViTokenizer.tokenize(_PUNCT.sub(" ", text.lower()))
    return [t for t in seg.split() if t.strip("_")]

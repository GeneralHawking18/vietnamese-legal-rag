"""Reciprocal Rank Fusion."""
from collections.abc import Sequence

from src.features.legal_qa.domain.entities import RetrievedChunk


def rrf_fuse(lists: Sequence[Sequence[RetrievedChunk]], k: int = 60, top_k: int = 50) -> list[RetrievedChunk]:
    """Gộp nhiều danh sách xếp hạng bằng RRF: score = Σ 1/(k + rank), rank từ 1.

    Args:
        lists: Các danh sách đã xếp hạng.
        k (int): Hằng số làm mượt.
        top_k (int): Số kết quả giữ lại.

    Returns:
        list[RetrievedChunk]: Danh sách gộp, điểm là điểm RRF.
    """
    score: dict[str, float] = {}
    chunk_of = {}
    for lst in lists:
        for rank, rc in enumerate(lst, start=1):
            score[rc.chunk.id] = score.get(rc.chunk.id, 0.0) + 1.0 / (k + rank)
            chunk_of.setdefault(rc.chunk.id, rc.chunk)
    best = sorted(score, key=score.get, reverse=True)[:top_k]
    return [RetrievedChunk(chunk_of[i], score[i]) for i in best]

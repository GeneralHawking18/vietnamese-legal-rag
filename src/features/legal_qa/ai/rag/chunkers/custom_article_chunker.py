"""Chunker theo cấu trúc điều luật: nguyên điều → theo khoản → cửa sổ trượt."""
import re

from src.features.legal_qa.domain.entities import Chunk, LegalArticle
from src.features.legal_qa.domain.interfaces import IChunker

_CLAUSE = re.compile(r"(?m)^(?=\s*\d+\.\s)")


class ArticleChunker(IChunker):
    """Cắt điều luật giữ cấu trúc pháp lý.

    Điều ngắn giữ nguyên; điều dài tách theo khoản ("1.", "2."...), gộp các
    khoản ngắn liền nhau; khoản vẫn dài thì cắt cửa sổ trượt theo từ.
    Mọi chunk bắt đầu bằng tiêu đề điều để giữ ngữ cảnh.

    Attributes:
        max_words (int): Ngưỡng số từ của một chunk (không tính tiêu đề).
        window (int): Kích thước cửa sổ khi phải cắt cứng.
        overlap (int): Số từ chồng lấn giữa các cửa sổ.
    """

    def __init__(self, max_words: int = 400, window: int = 300, overlap: int = 50) -> None:
        self.max_words, self.window, self.overlap = max_words, window, overlap

    def _windows(self, words: list[str]) -> list[str]:
        step = self.window - self.overlap
        return [" ".join(words[i : i + self.window]) for i in range(0, max(len(words) - self.overlap, 1), step)]

    def split(self, article: LegalArticle) -> list[Chunk]:
        """Cắt một điều thành chunk.

        Args:
            article (LegalArticle): Điều luật.

        Returns:
            list[Chunk]: Các chunk, ordinal từ 0.
        """
        text = article.text.strip()
        pieces: list[str]
        if len(text.split()) <= self.max_words:
            pieces = [text]
        else:
            pieces, buf = [], []
            for part in (p.strip() for p in _CLAUSE.split(text) if p.strip()):
                words = part.split()
                if len(words) > self.max_words:
                    if buf:
                        pieces.append(" ".join(buf)); buf = []
                    pieces.extend(self._windows(words))
                elif len(buf) + len(words) > self.max_words:
                    pieces.append(" ".join(buf)); buf = list(words)
                else:
                    buf.extend(words)
            if buf:
                pieces.append(" ".join(buf))
        return [
            Chunk(id=f"{article.id}#{i}", article_id=article.id, text=f"{article.title}\n{p}", ordinal=i)
            for i, p in enumerate(pieces)
        ]


class WindowChunker(IChunker):
    """Chunker cửa sổ cố định — dùng cho chunk con của parent–child.

    Attributes:
        window (int): Số từ mỗi chunk con.
        overlap (int): Số từ chồng lấn.
    """

    def __init__(self, window: int = 128, overlap: int = 32) -> None:
        self.window, self.overlap = window, overlap

    def split(self, article: LegalArticle) -> list[Chunk]:
        """Cắt điều thành các cửa sổ cố định, kèm tiêu đề."""
        words = article.text.split()
        step = self.window - self.overlap
        starts = range(0, max(len(words) - self.overlap, 1), step)
        return [
            Chunk(f"{article.id}~{i}", article.id, f"{article.title}\n{' '.join(words[s:s + self.window])}", i)
            for i, s in enumerate(starts)
        ]

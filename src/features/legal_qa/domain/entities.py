"""Entities và value objects cốt lõi của bài toán hỏi đáp pháp luật."""
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class LegalArticle:
    """Một điều luật trong kho.

    Attributes:
        id (str): Mã điều, dạng "01/2009/tt-bnn+1".
        doc_id (str): Số hiệu văn bản chứa điều này.
        title (str): Tiêu đề điều ("Điều 1. Phạm vi áp dụng").
        text (str): Nội dung điều.
    """

    id: str
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    """Một đoạn cắt ra từ điều luật, đơn vị được index.

    Attributes:
        id (str): Mã chunk, dạng "<article_id>#<ordinal>".
        article_id (str): Điều luật cha.
        text (str): Nội dung đoạn (đã kèm tiêu đề điều).
        ordinal (int): Thứ tự đoạn trong điều.
    """

    id: str
    article_id: str
    text: str
    ordinal: int


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk kèm điểm truy hồi.

    Attributes:
        chunk (Chunk): Đoạn được lấy về.
        score (float): Điểm (càng cao càng liên quan).
    """

    chunk: Chunk
    score: float


@dataclass
class RetrievalResult:
    """Kết quả truy hồi của một pipeline cho một câu hỏi.

    Attributes:
        chunks (list[RetrievedChunk]): Các chunk đã xếp hạng.
        llm_calls (int): Số lượt gọi LLM đã dùng khi truy hồi.
        trace (dict): Thông tin gỡ lỗi (truy vấn đã viết lại, công cụ đã chọn...).
    """

    chunks: list[RetrievedChunk]
    llm_calls: int = 0
    trace: dict = field(default_factory=dict)

    def top_articles(self, k: int) -> list[str]:
        """Quy chunk về điều luật, khử trùng lặp, giữ hạng cao nhất.

        Args:
            k (int): Số điều cần lấy.

        Returns:
            list[str]: Tối đa k mã điều theo thứ tự hạng.
        """
        seen: list[str] = []
        for rc in self.chunks:
            if rc.chunk.article_id not in seen:
                seen.append(rc.chunk.article_id)
            if len(seen) == k:
                break
        return seen


@dataclass(frozen=True)
class Citation:
    """Trích dẫn điều luật trong câu trả lời.

    Attributes:
        article_id (str): Mã điều được trích.
        title (str): Tiêu đề điều.
        quote (str): Câu trích nguyên văn ngắn.
    """

    article_id: str
    title: str
    quote: str


@dataclass(frozen=True)
class Answer:
    """Câu trả lời của chatbot.

    Attributes:
        text (str): Nội dung trả lời.
        citations (list[Citation]): Các điều luật làm căn cứ.
        refused (bool): True nếu hệ thống từ chối vì thiếu căn cứ.
        pipeline (str): Tên pipeline đã dùng.
        llm_calls (int): Tổng số lượt gọi LLM.
        latency_ms (float): Thời gian xử lý.
        context_ids (tuple[str, ...]): Các điều đã đưa vào context.
    """

    text: str
    citations: list[Citation]
    refused: bool
    pipeline: str = ""
    llm_calls: int = 0
    latency_ms: float = 0.0
    context_ids: tuple[str, ...] = ()
    dropped_citations: int = 0
    llm_failed: bool = False

    def validate_citations(self, allowed: set[str]) -> "Answer":
        """Loại trích dẫn không nằm trong context; không còn trích dẫn thì từ chối.

        Args:
            allowed (set[str]): Mã điều đã đưa vào context.

        Returns:
            Answer: Bản sao đã lọc trích dẫn.
        """
        kept = [c for c in self.citations if c.article_id in allowed]
        return replace(self, citations=kept, refused=self.refused or not kept,
                       dropped_citations=len(self.citations) - len(kept))

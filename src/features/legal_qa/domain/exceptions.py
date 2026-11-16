"""Typed domain exceptions cho feature legal_qa."""


class PipelineNotFoundError(Exception):
    """Raise khi tên pipeline không tồn tại."""

    def __init__(self, name: str) -> None:
        super().__init__(f"Không có pipeline '{name}'.")
        self.name = name


class EmptyQuestionError(Exception):
    """Raise khi câu hỏi rỗng."""

    def __init__(self) -> None:
        super().__init__("Câu hỏi không được để trống.")


class LLMProviderError(Exception):
    """Raise khi gọi LLM thất bại hoặc trả về nội dung không đọc được."""

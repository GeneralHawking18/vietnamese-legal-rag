"""Cấu hình ứng dụng — đọc từ .env qua pydantic-settings."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class AppSettings(BaseSettings):
    """Biến môi trường được validate khi khởi động.

    Attributes:
        DATABASE_DSN (str): Chuỗi kết nối Postgres + pgvector.
        LLM_PROVIDER (str): claude_cli | gemini | ollama.
        LLM_MODEL (str): Tên model cho provider đã chọn.
        GEMINI_API_KEY (str): Key Gemini (chỉ cần khi dùng gemini).
        GEMINI_DAILY_LIMIT (int): Trần số lượt gọi Gemini mỗi ngày.
        OLLAMA_HOST (str): Địa chỉ Ollama.
        EMBED_MODEL (str): Model embedding dense.
        RERANK_MODEL (str): Model cross-encoder rerank.
        DEVICE (str): mps | cpu | cuda.
        LOG_LEVEL (str): Mức log.
    """

    DATABASE_DSN: str = "postgresql://legal:legal@localhost:5433/legal_rag"
    LLM_PROVIDER: str = "claude_cli"
    LLM_MODEL: str = "haiku"
    GEMINI_API_KEY: str = ""
    GEMINI_DAILY_LIMIT: int = 500
    OLLAMA_HOST: str = "http://localhost:11434"
    EMBED_MODEL: str = "BAAI/bge-m3"
    RERANK_MODEL: str = "BAAI/bge-reranker-v2-m3"
    DEVICE: str = "mps"
    LOG_LEVEL: str = "INFO"
    ARTIFACTS_DIR: Path = ROOT / "artifacts"
    DATA_DIR: Path = ROOT / "data" / "raw"
    REPORTS_DIR: Path = ROOT / "reports"

    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore")


settings = AppSettings()

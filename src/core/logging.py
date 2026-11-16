"""Cấu hình Loguru tập trung. Mọi module chỉ import logger từ đây."""
import sys

from loguru import logger

from src.core.config import settings


def setup_logging() -> None:
    """Khởi tạo sink và format log một lần duy nhất."""
    logger.remove()
    logger.add(
        sys.stderr,
        level=settings.LOG_LEVEL,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <7}</level> | <cyan>{name}</cyan> - {message}",
    )


setup_logging()

__all__ = ["logger"]

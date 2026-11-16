"""Gọi Claude (mặc định Haiku) qua Claude Code CLI ở chế độ headless."""
import json
import subprocess
import tempfile
import time

from src.core.logging import logger
from src.features.legal_qa.domain.exceptions import LLMProviderError
from src.features.legal_qa.domain.interfaces import ILLMProvider


class ClaudeCliProvider(ILLMProvider):
    """`claude -p` không công cụ, không lưu session, prompt qua stdin.

    Attributes:
        model (str): Bí danh model (haiku, sonnet...).
        timeout (int): Giây chờ tối đa mỗi lượt.
        retries (int): Số lần thử lại khi lỗi.
    """

    def __init__(self, model: str = "haiku", timeout: int = 180, retries: int = 2, binary: str = "claude") -> None:
        self.model, self.timeout, self.retries, self.binary = model, timeout, retries, binary
        self._cwd = tempfile.mkdtemp(prefix="legal_rag_cli_")

    def complete(self, prompt: str, system: str = "") -> str:
        """Gửi prompt, trả trường `result` của đầu ra JSON."""
        cmd = [self.binary, "-p", "--model", self.model, "--tools", "", "--setting-sources", "",
               "--no-session-persistence", "--output-format", "json"]
        if system:
            cmd += ["--system-prompt", system]
        last = ""
        for attempt in range(self.retries + 1):
            try:
                p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=self.timeout, cwd=self._cwd)
                data = json.loads(p.stdout)
                if not data.get("is_error") and isinstance(data.get("result"), str):
                    return data["result"]
                last = str(data.get("result") or data.get("subtype"))[:300]
            except (subprocess.TimeoutExpired, json.JSONDecodeError) as e:
                last = f"{type(e).__name__}: {str(e)[:200]}"
            logger.warning(f"[ClaudeCli] lượt {attempt + 1} lỗi: {last}")
            time.sleep(2 * (attempt + 1))
        raise LLMProviderError(f"Claude CLI thất bại: {last}")

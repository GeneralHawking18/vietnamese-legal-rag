"""Gọi model local qua Ollama HTTP API."""
import httpx

from src.features.legal_qa.domain.exceptions import LLMProviderError
from src.features.legal_qa.domain.interfaces import ILLMProvider


class OllamaProvider(ILLMProvider):
    """Provider Ollama (/api/generate, temperature 0)."""

    def __init__(self, model: str, host: str, timeout: float = 300) -> None:
        self.model, self.host, self.timeout = model, host.rstrip("/"), timeout

    def complete(self, prompt: str, system: str = "") -> str:
        """Gọi /api/generate không stream."""
        try:
            r = httpx.post(f"{self.host}/api/generate", timeout=self.timeout, json={
                "model": self.model, "prompt": prompt, "system": system, "stream": False,
                "options": {"temperature": 0}})
            r.raise_for_status()
            return r.json()["response"]
        except (httpx.HTTPError, KeyError) as e:
            raise LLMProviderError(f"Ollama lỗi: {e}") from e

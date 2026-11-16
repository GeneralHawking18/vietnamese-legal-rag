"""Gọi Gemini (Flash Lite) bằng SDK google-genai, có trần lượt/ngày."""
import datetime as dt
import json
import threading
import time
from pathlib import Path

from src.features.legal_qa.domain.exceptions import LLMProviderError
from src.features.legal_qa.domain.interfaces import ILLMProvider


class QuotaExceededError(LLMProviderError):
    """Raise khi đã chạm trần lượt gọi trong ngày."""


class GeminiProvider(ILLMProvider):
    """Provider Gemini với bộ đếm quota lưu file và giãn cách theo phút.

    Attributes:
        model (str): Tên model Gemini.
        daily_limit (int): Trần lượt/ngày.
        rpm (int): Số lượt tối đa mỗi phút.
    """

    def __init__(self, model: str, api_key: str, daily_limit: int, counter_path: Path, rpm: int = 15) -> None:
        if not api_key:
            raise LLMProviderError("Thiếu GEMINI_API_KEY trong .env")
        from google import genai

        self.client = genai.Client(api_key=api_key)
        self.model, self.daily_limit, self.rpm = model, daily_limit, rpm
        self.counter_path = Path(counter_path)
        self._lock, self._last = threading.Lock(), 0.0

    def _take(self) -> None:
        with self._lock:
            today = dt.date.today().isoformat()
            data = json.loads(self.counter_path.read_text()) if self.counter_path.exists() else {}
            if data.get(today, 0) >= self.daily_limit:
                raise QuotaExceededError(f"Đã dùng hết {self.daily_limit} lượt Gemini hôm nay.")
            data[today] = data.get(today, 0) + 1
            self.counter_path.parent.mkdir(parents=True, exist_ok=True)
            self.counter_path.write_text(json.dumps(data))
            wait = 60.0 / self.rpm - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def complete(self, prompt: str, system: str = "") -> str:
        """Gọi generate_content với temperature 0."""
        from google.genai import types

        self._take()
        try:
            r = self.client.models.generate_content(
                model=self.model, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=system or None, temperature=0),
            )
            return r.text or ""
        except Exception as e:  # SDK ném nhiều loại lỗi khác nhau
            raise LLMProviderError(f"Gemini lỗi: {type(e).__name__}") from e

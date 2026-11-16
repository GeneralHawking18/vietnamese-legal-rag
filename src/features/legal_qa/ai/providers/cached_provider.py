"""Bọc provider bằng cache SQLite để chạy lại không tốn lượt gọi."""
import hashlib
import sqlite3
import threading
from pathlib import Path

from src.features.legal_qa.domain.interfaces import ILLMProvider


class CachedLLMProvider(ILLMProvider):
    """Cache theo sha256(namespace + system + prompt).

    Attributes:
        namespace (str): Thường là "<provider>:<model>".
        calls (int): Số lượt gọi thật.
        cache_hits (int): Số lượt lấy từ cache.
    """

    def __init__(self, inner: ILLMProvider, path: Path, namespace: str) -> None:
        self.inner, self.namespace = inner, namespace
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS cache (k TEXT PRIMARY KEY, v TEXT)")
        self._lock = threading.Lock()
        self.calls = self.cache_hits = 0

    def complete(self, prompt: str, system: str = "") -> str:
        """Trả từ cache nếu có, không thì gọi provider thật rồi lưu."""
        key = hashlib.sha256(f"{self.namespace}\x00{system}\x00{prompt}".encode()).hexdigest()
        with self._lock:
            row = self._db.execute("SELECT v FROM cache WHERE k = ?", (key,)).fetchone()
        if row:
            self.cache_hits += 1
            return row[0]
        out = self.inner.complete(prompt, system)
        with self._lock:
            self.calls += 1
            self._db.execute("INSERT OR REPLACE INTO cache VALUES (?, ?)", (key, out))
            self._db.commit()
        return out

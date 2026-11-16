"""Lưu kết quả từng câu dạng JSONL, ghi ngay để chạy tiếp được."""
import json
import threading
from pathlib import Path


class JsonlResultStore:
    """Một file JSONL cho mỗi (thí nghiệm, pipeline).

    Attributes:
        root (Path): Thư mục gốc.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def path(self, pipeline: str) -> Path:
        """Đường dẫn file của pipeline."""
        return self.root / f"{pipeline}.jsonl"

    def rows(self, pipeline: str) -> list[dict]:
        """Đọc mọi dòng (bỏ dòng hỏng cuối file nếu bị ngắt giữa chừng)."""
        p = self.path(pipeline)
        if not p.exists():
            return []
        out = []
        for line in p.read_text(encoding="utf-8").splitlines():
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def done(self, pipeline: str) -> set[str]:
        """Tập qid đã có kết quả."""
        return {r["qid"] for r in self.rows(pipeline)}

    def append(self, pipeline: str, row: dict) -> None:
        """Ghi một dòng và flush ngay."""
        p = self.path(pipeline)
        with self._lock:
            broken = p.exists() and p.stat().st_size > 0 and not p.read_bytes().endswith(b"\n")
            with open(p, "a", encoding="utf-8") as f:
                f.write(("\n" if broken else "") + json.dumps(row, ensure_ascii=False) + "\n")

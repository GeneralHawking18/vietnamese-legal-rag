"""Kiểm định chênh lệch giữa hai pipeline trên cùng tập câu hỏi (paired bootstrap)."""
import random
from collections.abc import Sequence


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 10000, seed: int = 42) -> dict[str, float]:
    """Bootstrap ghép cặp cho chênh lệch trung bình (b - a).

    Args:
        a: Điểm từng câu của pipeline A.
        b: Điểm từng câu của pipeline B (cùng thứ tự câu).
        n (int): Số lần lấy mẫu lại.
        seed (int): Seed cố định.

    Returns:
        dict: delta, ci_low, ci_high (95%), p (hai phía: tỉ lệ mẫu có dấu ngược hoặc bằng 0).
    """
    if len(a) != len(b) or not a:
        raise ValueError("Hai dãy phải cùng độ dài và khác rỗng")  # lỗi lập trình, không phải lỗi nghiệp vụ
    d = [y - x for x, y in zip(a, b)]
    m = len(d)
    delta = sum(d) / m
    rng = random.Random(seed)
    means = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    opposite = sum(1 for x in means if (x <= 0 if delta > 0 else x >= 0))
    return {"delta": delta, "ci_low": means[int(0.025 * n)], "ci_high": means[int(0.975 * n) - 1],
            "p": min(1.0, 2 * opposite / n)}

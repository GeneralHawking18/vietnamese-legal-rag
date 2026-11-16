"""Đọc JSON "lỏng" từ đầu ra LLM."""
import json
import re

from src.features.legal_qa.domain.exceptions import LLMProviderError

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_json_loose(text: str) -> dict | list:
    """Bỏ rào ```json, lấy khối {...} hoặc [...] đầu tiên rồi parse.

    Args:
        text (str): Đầu ra thô của LLM.

    Raises:
        LLMProviderError: Không tìm được JSON hợp lệ.

    Returns:
        dict | list: Đối tượng JSON.
    """
    m = _FENCE.search(text)
    body = m.group(1) if m else text
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        i, j = body.find(open_ch), body.rfind(close_ch)
        if i != -1 and j > i:
            try:
                return json.loads(body[i : j + 1])
            except json.JSONDecodeError:
                continue
    raise LLMProviderError(f"Không đọc được JSON từ LLM: {text[:200]!r}")

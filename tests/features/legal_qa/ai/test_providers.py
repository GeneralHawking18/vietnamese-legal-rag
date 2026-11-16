import json
from unittest.mock import MagicMock, patch
import pytest
from src.features.legal_qa.ai.providers.cached_provider import CachedLLMProvider
from src.features.legal_qa.ai.providers.claude_cli_provider import ClaudeCliProvider
from src.features.legal_qa.ai.providers.json_utils import parse_json_loose
from src.features.legal_qa.domain.exceptions import LLMProviderError


def test_cache_when_same_prompt_twice_should_call_inner_once(tmp_path):
    inner = MagicMock(); inner.complete.return_value = "ok"
    p = CachedLLMProvider(inner, tmp_path / "c.sqlite", "x:y")
    assert p.complete("hi", "s") == p.complete("hi", "s") == "ok"
    assert inner.complete.call_count == 1 and p.cache_hits == 1 and p.calls == 1


def test_parse_json_loose_handles_fence_and_noise():
    assert parse_json_loose('Đây:\n```json\n{"a": [1]}\n```\nhết') == {"a": [1]}
    assert parse_json_loose('kết quả: ["x", "y"] nhé') == ["x", "y"]
    with pytest.raises(LLMProviderError):
        parse_json_loose("không có json")


def test_claude_cli_when_is_error_should_raise_after_retries():
    out = MagicMock(stdout=json.dumps({"is_error": True, "result": "rate limit"}))
    with patch("subprocess.run", return_value=out) as run, patch("time.sleep"):
        with pytest.raises(LLMProviderError):
            ClaudeCliProvider(retries=1).complete("x")
    assert run.call_count == 2


def test_claude_cli_returns_result_field():
    out = MagicMock(stdout=json.dumps({"is_error": False, "result": "Hà Nội"}))
    with patch("subprocess.run", return_value=out):
        assert ClaudeCliProvider().complete("x") == "Hà Nội"

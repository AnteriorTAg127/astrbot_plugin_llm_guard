"""Regression tests for LLM judge timeout safety."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from llm_guard import judge  # noqa: E402
from llm_guard.config import Config  # noqa: E402


class _Event:
    unified_msg_origin = "test:group:1"

    def get_platform_name(self) -> str:
        return "test"

    def get_group_id(self) -> str:
        return "1"

    def is_private_chat(self) -> bool:
        return False

    def get_sender_id(self) -> str:
        return "user1"

    @property
    def message_str(self) -> str:
        return "hello world"


class _Context:
    def __init__(self) -> None:
        self.timeout_seen: list[float] = []

    async def get_current_chat_provider_id(self, umo: str) -> str:
        return "provider-a"

    async def llm_generate(self, **kwargs: Any) -> Any:
        self.timeout_seen.append(kwargs.get("timeout"))
        return SimpleNamespace(
            completion_text='{"compliant": false, "confidence": 95, "reason": "blocked"}'
        )


@pytest.mark.asyncio
async def test_judge_does_not_fail_open_with_zero_timeout(monkeypatch) -> None:
    monkeypatch.setattr(judge, "_get_cache", lambda config: None)
    async def _empty_chat_history(*args: Any) -> list[str]:
        return []

    monkeypatch.setattr(judge, "_collect_chat_history", _empty_chat_history)
    monkeypatch.setattr(judge, "_collect_group_recent", lambda *a: [])
    context = _Context()
    cfg = Config.from_config({"llm_judge_timeout": 0, "judge_cache_ttl": 0})

    ok, _reason, outcome = await judge.judge(
        _Event(), context, cfg, None
    )

    assert ok is False
    assert outcome == judge._JudgeOutcome.LLM_REJECTED
    assert context.timeout_seen == [None]
    assert cfg.llm_judge_timeout == 30

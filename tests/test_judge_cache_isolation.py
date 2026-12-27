"""Regression tests for cache-key isolation across providers and contexts."""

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
from llm_guard.judge_cache import JudgeCache  # noqa: E402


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


class _Provider:
    def __init__(self, model: str) -> None:
        self._model = model

    def get_model(self) -> str:
        return self._model


class _ProviderManager:
    def __init__(self, providers: dict[str, _Provider]) -> None:
        self.providers = providers

    async def get_provider_by_id(self, pid: str) -> _Provider | None:
        return self.providers.get(pid)


class _Context:
    """Context stub with session history and per-provider model metadata."""

    def __init__(
        self,
        provider_id: str = "provider-a",
        providers: dict[str, _Provider] | None = None,
        chat_lines: list[str] | None = None,
    ) -> None:
        self.provider_id = provider_id
        self.provider_manager = _ProviderManager(providers or {})
        self.chat_lines = chat_lines or []
        self.calls: list[dict[str, Any]] = []
        self.responses: list[str] = []

    async def get_current_chat_provider_id(self, umo: str) -> str:
        return self.provider_id

    @property
    def conversations(self) -> Any:
        return _ConversationManager(self.chat_lines)

    async def llm_generate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        text = (
            self.responses.pop(0)
            if self.responses
            else '{"compliant": true, "confidence": 90, "reason": "ok"}'
        )
        return SimpleNamespace(completion_text=text)


class _ConversationManager:
    def __init__(self, lines: list[str]) -> None:
        self.lines = lines

    async def get_curr_conversation_id(self, umo: str) -> str:
        return "conv-1"

    async def get_conversation(self, umo: str, cid: str) -> Any:
        return SimpleNamespace(
            history=[{"role": "user", "content": line} for line in self.lines]
        )



@pytest.fixture
def cache_setup(monkeypatch):
    """Use an isolated cache instance with real _get_cache disabled."""
    cache = JudgeCache(max_size=16, ttl_seconds=300)
    monkeypatch.setattr(judge, "_get_cache", lambda config: cache)
    monkeypatch.setattr(judge, "_collect_group_recent", lambda *a: [])
    return cache


@pytest.mark.asyncio
async def test_cache_hits_for_identical_provider_and_context(cache_setup) -> None:
    context = _Context(providers={"provider-a": _Provider("model-x")})
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})

    first = await judge.judge(_Event(), context, cfg, None)
    second = await judge.judge(_Event(), context, cfg, None)

    assert first == second
    assert len(context.calls) == 1
    assert len(cache_setup) == 1


@pytest.mark.asyncio
async def test_cache_isolated_by_provider_id_and_model(cache_setup) -> None:
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    providers = {
        "provider-a": _Provider("model-x"),
        "provider-b": _Provider("model-x"),
    }
    context_a = _Context("provider-a", providers)
    context_b = _Context("provider-b", providers)

    await judge.judge(_Event(), context_a, cfg, None)
    await judge.judge(_Event(), context_b, cfg, None)
    assert len(context_a.calls) == 1
    assert len(context_b.calls) == 1
    assert len(cache_setup) == 2

    # Same provider ID but the underlying model changed -> no stale hit.
    providers["provider-a"] = _Provider("model-y")
    context_a2 = _Context("provider-a", providers)
    await judge.judge(_Event(), context_a2, cfg, None)
    assert len(context_a2.calls) == 1
    assert len(cache_setup) == 3


@pytest.mark.asyncio
async def test_cache_isolated_by_chat_history_context(cache_setup) -> None:
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    context_a = _Context(chat_lines=["用户: previous A"])
    context_b = _Context(chat_lines=["用户: previous B"])

    await judge.judge(_Event(), context_a, cfg, None)
    await judge.judge(_Event(), context_b, cfg, None)

    assert len(context_a.calls) == 1
    assert len(context_b.calls) == 1
    assert len(cache_setup) == 2
    assert context_a.calls[0]["prompt"] != context_b.calls[0]["prompt"]


@pytest.mark.asyncio
async def test_cache_does_not_mix_verdicts_across_providers(cache_setup) -> None:
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    reject = '{"compliant": false, "confidence": 95, "reason": "blocked"}'
    approve = '{"compliant": true, "confidence": 95, "reason": "ok"}'
    providers = {"provider-a": _Provider("model-x"), "provider-b": _Provider("model-x")}

    context_a = _Context("provider-a", providers)
    context_a.responses = [reject]
    context_b = _Context("provider-b", providers)
    context_b.responses = [approve]

    ok_a, _, outcome_a = await judge.judge(_Event(), context_a, cfg, None)
    ok_b, _, outcome_b = await judge.judge(_Event(), context_b, cfg, None)

    assert (ok_a, outcome_a) == (False, judge._JudgeOutcome.LLM_REJECTED)
    assert (ok_b, outcome_b) == (True, judge._JudgeOutcome.LLM_APPROVED)

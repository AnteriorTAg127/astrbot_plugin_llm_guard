"""Regression tests for cache-key isolation across providers and contexts."""

from __future__ import annotations

import asyncio
import hashlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from llm_guard import judge
from llm_guard.config import Config
from llm_guard.judge_cache import JudgeCache, normalize_text
from llm_guard.metrics import metrics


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
    """Use an isolated cache instance plus controllable group-history buffer."""
    cache = JudgeCache(max_size=16, ttl_seconds=300)
    group_recent: list[str] = []
    history_reads: list[str] = []
    monkeypatch.setattr(judge, "_get_cache", lambda config: cache)
    monkeypatch.setattr(judge, "_collect_group_recent", lambda *a: list(group_recent))
    real_collect_chat_history = judge._collect_chat_history

    def _counting_collect_chat_history(context, umo, n):
        history_reads.append(umo)
        return real_collect_chat_history(context, umo, n)

    monkeypatch.setattr(judge, "_collect_chat_history", _counting_collect_chat_history)
    return SimpleNamespace(
        cache=cache, group_recent=group_recent, history_reads=history_reads
    )


@pytest.mark.asyncio
async def test_cache_hits_for_identical_provider_and_context(cache_setup) -> None:
    context = _Context(providers={"provider-a": _Provider("model-x")})
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})

    first = await judge.judge(_Event(), context, cfg, None)
    second = await judge.judge(_Event(), context, cfg, None)

    assert first == second
    assert len(context.calls) == 1
    assert len(cache_setup.cache) == 1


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
    assert len(cache_setup.cache) == 2

    # Same provider ID but the underlying model changed -> no stale hit.
    providers["provider-a"] = _Provider("model-y")
    context_a2 = _Context("provider-a", providers)
    await judge.judge(_Event(), context_a2, cfg, None)
    assert len(context_a2.calls) == 1
    assert len(cache_setup.cache) == 3


@pytest.mark.asyncio
async def test_cache_hits_across_different_chat_history_context(cache_setup) -> None:
    """Same normalized text must hit cache even when chat history changes."""
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    context_a = _Context(chat_lines=["用户: previous A"])
    context_b = _Context(chat_lines=["用户: previous B"])

    await judge.judge(_Event(), context_a, cfg, None)
    await judge.judge(_Event(), context_b, cfg, None)

    assert len(context_a.calls) == 1
    assert len(context_b.calls) == 0
    assert len(cache_setup.cache) == 1
    assert len(cache_setup.history_reads) == 1


@pytest.mark.asyncio
async def test_cache_hits_across_different_group_history(cache_setup) -> None:
    """Same normalized text must hit cache even when group buffer changes."""
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    context_a = _Context()
    context_b = _Context()

    await judge.judge(_Event(), context_a, cfg, None)
    cache_setup.group_recent.append("其他用户: unrelated group message")
    await judge.judge(_Event(), context_b, cfg, None)

    assert len(context_a.calls) == 1
    assert len(context_b.calls) == 0
    assert len(cache_setup.cache) == 1
    assert len(cache_setup.history_reads) == 1


@pytest.mark.asyncio
async def test_cache_isolated_by_policy_and_normalizes_text(cache_setup) -> None:
    """Policy/threshold changes invalidate cache; case/whitespace variants share it."""
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    context_a = _Context()
    context_b = _Context()

    first = await judge.judge(_Event(), context_a, cfg, None)
    assert len(context_a.calls) == 1

    # Case and whitespace normalization still hit the same key.
    class _VariantEvent(_Event):
        @property
        def message_str(self) -> str:
            return "  HELLO   WORLD  "

    second = await judge.judge(_VariantEvent(), context_b, cfg, None)
    assert second == first
    assert len(context_b.calls) == 0
    assert len(cache_setup.cache) == 1

    # Policy threshold change invalidates the old verdict.
    cfg_strict = Config.from_config(
        {"judge_cache_ttl": 300, "judge_cache_size": 16, "llm_block_confidence": 80}
    )
    context_c = _Context()
    await judge.judge(_Event(), context_c, cfg_strict, None)
    assert len(context_c.calls) == 1
    assert len(cache_setup.cache) == 2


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


@pytest.mark.asyncio
async def test_cache_skipped_for_empty_sender_id(cache_setup, monkeypatch) -> None:
    """Empty sender IDs must never share a cached verdict across users."""
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    senders = iter(["userX", "", "userY", ""])
    monkeypatch.setattr(_Event, "get_sender_id", lambda self: next(senders))

    context = _Context()
    context.responses = [
        '{"compliant": false, "confidence": 95, "reason": "blocked"}',
        '{"compliant": true, "confidence": 95, "reason": "ok"}',
        '{"compliant": true, "confidence": 95, "reason": "ok"}',
        '{"compliant": false, "confidence": 95, "reason": "blocked"}',
    ]

    first = await judge.judge(_Event(), context, cfg, None)
    empty_x = await judge.judge(_Event(), context, cfg, None)
    other_user = await judge.judge(_Event(), context, cfg, None)
    empty_y = await judge.judge(_Event(), context, cfg, None)

    assert first[0] is False
    assert empty_x[0] is True
    assert other_user[0] is True
    assert empty_y[0] is False
    assert len(context.calls) == 4
    assert len(cache_setup.cache) == 2


def test_make_key_escapes_pipe_separators() -> None:
    """Unescaped '|' in scope fields must not allow two field tuples to collide."""
    cache = JudgeCache(max_size=16, ttl_seconds=300)
    text = "hello world"
    digest = hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()

    key_a = cache.make_key("g|p", "u", text, "h", "f")
    key_b = cache.make_key("g", "p|u", text, "h", "f")

    assert key_a == f"g\\|p|u|h|f|{digest}"
    assert key_b == f"g|p\\|u|h|f|{digest}"
    assert key_a != key_b


@pytest.mark.asyncio
async def test_single_flight_coalesces_concurrent_verdicts(
    cache_setup, monkeypatch
) -> None:
    """Concurrent identical verdicts trigger only one LLM call."""
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    release = asyncio.Event()
    started = asyncio.Event()

    class _SlowContext(_Context):
        async def llm_generate(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            started.set()
            await release.wait()
            return SimpleNamespace(
                completion_text='{"compliant": false, "confidence": 95, "reason": "blocked"}'
            )

    context = _SlowContext()
    tasks = [
        asyncio.create_task(judge.judge(_Event(), context, cfg, None))
        for _ in range(10)
    ]

    # Wait until the leader is blocked inside llm_generate; followers must be
    # waiting on the in-flight Future rather than launching their own LLM calls.
    await asyncio.wait_for(started.wait(), timeout=2)
    await asyncio.sleep(0)
    release.set()
    verdicts = await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)

    assert all(
        v == (False, "blocked", judge._JudgeOutcome.LLM_REJECTED) for v in verdicts
    )
    assert len(context.calls) == 1
    assert len(cache_setup.cache) == 1
    assert len(cache_setup.history_reads) == 1


@pytest.mark.asyncio
async def test_single_flight_with_cache_disabled(cache_setup, monkeypatch) -> None:
    """ttl=0 disables caching but still coalesces concurrent bursts."""
    cfg = Config.from_config({"judge_cache_ttl": 0, "judge_cache_size": 16})
    release = asyncio.Event()
    started = asyncio.Event()

    class _SlowContext(_Context):
        async def llm_generate(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            started.set()
            await release.wait()
            return SimpleNamespace(
                completion_text='{"compliant": true, "confidence": 90, "reason": "ok"}'
            )

    monkeypatch.setattr(judge, "_get_cache", lambda config: None)
    context = _SlowContext()
    tasks = [
        asyncio.create_task(judge.judge(_Event(), context, cfg, None))
        for _ in range(5)
    ]
    await asyncio.wait_for(started.wait(), timeout=2)
    await asyncio.sleep(0)
    release.set()
    verdicts = await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)

    assert all(v[0] is True for v in verdicts)
    assert len(context.calls) == 1
    assert len(cache_setup.cache) == 0


@pytest.mark.asyncio
async def test_single_flight_follower_cancellation_propagates(
    cache_setup, monkeypatch
) -> None:
    """N1: cancelling a follower propagates CancelledError, no error metric."""
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    release = asyncio.Event()
    started = asyncio.Event()

    class _SlowContext(_Context):
        async def llm_generate(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            started.set()
            await release.wait()
            return SimpleNamespace(
                completion_text='{"compliant": true, "confidence": 90, "reason": "ok"}'
            )

    context = _SlowContext()
    errors_before = metrics.snapshot().get("error", 0)
    leader = asyncio.create_task(judge.judge(_Event(), context, cfg, None))
    await asyncio.wait_for(started.wait(), timeout=2)
    follower = asyncio.create_task(judge.judge(_Event(), context, cfg, None))
    await asyncio.sleep(0)
    follower.cancel()
    with pytest.raises(asyncio.CancelledError):
        await follower
    release.set()
    await asyncio.wait_for(leader, timeout=2)

    assert metrics.snapshot().get("error", 0) == errors_before
    assert len(context.calls) == 1


@pytest.mark.asyncio
async def test_single_flight_leader_cancellation_propagates_to_followers(
    cache_setup,
) -> None:
    """P1: cancelling the leader cancels the shared Future instead of hanging followers."""
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    release = asyncio.Event()
    started = asyncio.Event()

    class _SlowContext(_Context):
        async def llm_generate(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            started.set()
            await release.wait()
            return SimpleNamespace(
                completion_text='{"compliant": true, "confidence": 90, "reason": "ok"}'
            )

    context = _SlowContext()
    errors_before = metrics.snapshot().get("error", 0)
    leader = asyncio.create_task(judge.judge(_Event(), context, cfg, None))
    await asyncio.wait_for(started.wait(), timeout=2)
    follower = asyncio.create_task(judge.judge(_Event(), context, cfg, None))
    await asyncio.sleep(0)

    leader.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(leader, timeout=2)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(follower, timeout=2)

    assert not judge._INFLIGHT
    assert metrics.snapshot().get("error", 0) == errors_before
    assert len(cache_setup.cache) == 0
    release.set()


@pytest.mark.asyncio
async def test_single_flight_uses_separate_metric(
    cache_setup, monkeypatch
) -> None:
    """N3: coalesced followers count single_flight_hits, not cache_hits."""
    cfg = Config.from_config({"judge_cache_ttl": 300, "judge_cache_size": 16})
    release = asyncio.Event()
    started = asyncio.Event()
    snap = metrics.snapshot()
    cache_before = snap.get("cache_hits", 0)
    sf_before = snap.get("single_flight_hits", 0)

    class _SlowContext(_Context):
        async def llm_generate(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            started.set()
            await release.wait()
            return SimpleNamespace(
                completion_text='{"compliant": true, "confidence": 90, "reason": "ok"}'
            )

    context = _SlowContext()
    tasks = [
        asyncio.create_task(judge.judge(_Event(), context, cfg, None))
        for _ in range(4)
    ]
    await asyncio.wait_for(started.wait(), timeout=2)
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=2)

    snap_after = metrics.snapshot()
    assert snap_after.get("cache_hits", 0) == cache_before
    assert snap_after.get("single_flight_hits", 0) == sf_before + 3


@pytest.mark.asyncio
async def test_single_flight_follower_fails_open_on_leader_timeout(
    cache_setup, monkeypatch
) -> None:
    """A timing-out leader fails all followers open and writes no cache entry."""
    cfg = Config.from_config(
        {"judge_cache_ttl": 300, "judge_cache_size": 16, "llm_judge_timeout": 3}
    )

    class _HangingContext(_Context):
        async def llm_generate(self, **kwargs: Any) -> Any:
            self.calls.append(kwargs)
            await asyncio.sleep(10)
            return SimpleNamespace(completion_text="{}")

    context = _HangingContext()
    leader = asyncio.create_task(judge.judge(_Event(), context, cfg, None))
    await asyncio.sleep(0.05)
    follower = await asyncio.wait_for(
        judge.judge(_Event(), context, cfg, None), timeout=6
    )
    result = await asyncio.wait_for(leader, timeout=6)

    assert follower == (True, "", judge._JudgeOutcome.TIMEOUT)
    assert result == (True, "", judge._JudgeOutcome.TIMEOUT)
    assert len(context.calls) == 1
    assert len(cache_setup.cache) == 0

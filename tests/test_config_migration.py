"""Regression tests for one-time legacy default config migration."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

# main.py uses package-relative imports; load it as part of a package so
# initialize() can be exercised without booting the AstrBot host.
_spec = importlib.util.spec_from_file_location(
    "astrbot_plugin_llm_guard_main",
    _PLUGIN_ROOT / "main.py",
    submodule_search_locations=[str(_PLUGIN_ROOT)],
)
assert _spec is not None and _spec.loader is not None
main = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = main
_spec.loader.exec_module(main)
from llm_guard.config import (  # noqa: E402
    DEFAULT_JUDGE_CACHE_TTL,
    DEFAULT_LLM_JUDGE_SYSTEM_PROMPT,
    LEGACY_DEFAULT_JUDGE_CACHE_TTL,
    LEGACY_DEFAULT_LLM_JUDGE_SYSTEM_PROMPT,
)


class _DummyConfig(dict):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(kwargs)
        self.save_calls = 0

    def save_config(self) -> None:
        self.save_calls += 1


class _DummyStorage:
    async def init(self) -> None:
        return None

    async def clear_expired(self, *args: Any) -> None:
        return None

    async def list_keywords(self) -> list[tuple[int, str, bool]]:
        return []


def _make_plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, config: Any) -> Any:
    monkeypatch.setattr(main, "get_astrbot_plugin_data_path", lambda: str(tmp_path))
    monkeypatch.setattr(main, "Storage", lambda _path: _DummyStorage())
    return main.LLMGuardPlugin(
        SimpleNamespace(register_web_api=lambda *a: None), config
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("saved", "expected_ttl", "expected_saves"),
    [
        ({}, DEFAULT_JUDGE_CACHE_TTL, 1),
        (
            {"judge_cache_ttl": LEGACY_DEFAULT_JUDGE_CACHE_TTL},
            DEFAULT_JUDGE_CACHE_TTL,
            1,
        ),
        (
            {
                "judge_cache_ttl": 120,
                "llm_judge_system_prompt": "custom judge prompt",
            },
            120,
            0,
        ),
        (
            {
                "judge_cache_ttl": 0,
                "llm_judge_system_prompt": "custom judge prompt",
            },
            0,
            0,
        ),
    ],
)
async def test_legacy_default_ttl_migrates_and_custom_ttl_is_untouched(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    saved: dict[str, Any],
    expected_ttl: int,
    expected_saves: int,
) -> None:
    """Existing users with the v1.0.2 default TTL=300 are upgraded to 60s."""
    config = _DummyConfig(
        **({"llm_judge_system_prompt": LEGACY_DEFAULT_LLM_JUDGE_SYSTEM_PROMPT} | saved)
    )
    plugin = _make_plugin(tmp_path, monkeypatch, config)

    await plugin.initialize()

    assert config["judge_cache_ttl"] == expected_ttl
    if "llm_judge_system_prompt" not in saved:
        assert config["llm_judge_system_prompt"] == DEFAULT_LLM_JUDGE_SYSTEM_PROMPT
    assert config.save_calls == expected_saves


@pytest.mark.asyncio
async def test_custom_prompt_and_legacy_ttl_both_migrate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TTL migration is independent of prompt migration."""
    custom_prompt = "my custom judge prompt"
    config = _DummyConfig(
        llm_judge_system_prompt=custom_prompt,
        judge_cache_ttl=LEGACY_DEFAULT_JUDGE_CACHE_TTL,
    )
    plugin = _make_plugin(tmp_path, monkeypatch, config)

    await plugin.initialize()

    assert config["llm_judge_system_prompt"] == custom_prompt
    assert config["judge_cache_ttl"] == DEFAULT_JUDGE_CACHE_TTL
    assert config.save_calls == 1

"""Regression tests for the llm_guard Web API and config validation."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from starlette.requests import Request as StarletteRequest

_PLUGIN_ROOT = Path(__file__).resolve().parents[1]
if str(_PLUGIN_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_ROOT))

from astrbot.api.web import PluginMultiDict, PluginRequest, bind_request_context  # noqa: E402

from llm_guard import web_api  # noqa: E402
from llm_guard.config import Config  # noqa: E402
from llm_guard.schema_bounds import INT_BOUNDS  # noqa: E402


class _DummyStorage:
    """Minimal storage stub for handlers under test."""

    def __init__(self) -> None:
        self.keywords: list[tuple[int, str, bool]] = []

    async def list_keywords(self) -> list[tuple[int, str, bool]]:
        return list(self.keywords)

    async def add_keyword(self, word: str, is_regex: bool) -> bool:
        if any(kw == word for _, kw, _ in self.keywords):
            return False
        self.keywords.append((len(self.keywords) + 1, word, is_regex))
        return True

    async def remove_keyword(self, word: str) -> bool:
        before = len(self.keywords)
        self.keywords = [row for row in self.keywords if row[1] != word]
        return len(self.keywords) != before


class _DummyMatcher:
    def __init__(self) -> None:
        self.reload_calls = 0

    def reload(self, pairs: list[tuple[str, bool]], *, word_boundary: bool) -> None:
        self.reload_calls += 1


class _DummyConfig(dict):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(kwargs)
        self.save_calls = 0

    def save_config(self) -> None:
        self.save_calls += 1


class _DummyContext:
    def __init__(self) -> None:
        self.routes: dict[tuple[str, str], Any] = {}

    def register_web_api(self, route: str, handler: Any, methods: list[str], desc: str):
        self.routes[(route, methods[0])] = handler


class _FakeRequest(PluginRequest):
    """PluginRequest with controllable JSON body and query params."""

    def __init__(self, *, body: Any = None, query: dict[str, str] | None = None) -> None:
        raw_body = json.dumps(body if body is not None else {}).encode("utf-8")
        scope = {
            "type": "http",
            "method": "POST",
            "path": "/llm_guard",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
        }
        starlette_request = StarletteRequest(scope, receive=_once_receive(raw_body))
        super().__init__(starlette_request)
        self.query = PluginMultiDict[str](list((query or {}).items()))


def _once_receive(body: bytes):
    sent = False

    async def receive() -> dict:
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": body, "more_body": False}

    return receive


@pytest.fixture
def plugin_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Register routes against an isolated temporary wordlists directory."""
    wordlists = tmp_path / "astrbot_plugin_llm_guard" / "wordlists"
    wordlists.mkdir(parents=True)
    monkeypatch.setattr(
        web_api, "get_astrbot_plugin_data_path", lambda: str(tmp_path)
    )
    context = _DummyContext()
    plugin = SimpleNamespace(
        config=_DummyConfig(),
        storage=_DummyStorage(),
        matcher=_DummyMatcher(),
    )
    web_api.register_routes(context, plugin)
    return context, plugin, wordlists, tmp_path


def _call(handler, *, body: Any = None, query: dict[str, str] | None = None) -> dict:
    req = _FakeRequest(body=body, query=query)
    with bind_request_context(req):
        resp = asyncio.run(_await_handler(handler))
    return json.loads(resp.body)


async def _await_handler(handler):
    return await handler()


def test_int_bounds_match_conf_schema() -> None:
    with open(_PLUGIN_ROOT / "_conf_schema.json", encoding="utf-8") as fh:
        schema = json.load(fh)
    expected = {
        key: (spec["minimum"], spec["maximum"])
        for key, spec in schema.items()
        if spec.get("type") == "int"
    }
    assert INT_BOUNDS == expected
    assert INT_BOUNDS["llm_judge_timeout"] == (1, 300)


@pytest.mark.parametrize(
    "fname",
    [
        "../../../../data/plugins/astrbot_plugin_llm_guard/metadata.yaml",
        "../metadata.yaml",
        "../../secret.txt",
        "/etc/passwd",
        "sub/nested.txt",
        "sub\\nested.txt",
        "..",
        ".",
        "",
        "config.yaml",
        "notes.md",
        "not-a-txt",
        ".txt",
    ],
)
def test_wordlists_preview_rejects_unsafe_names(
    plugin_env, fname: str
) -> None:
    context, plugin, wordlists, tmp_path = plugin_env
    # Plant a real secret file outside wordlists/ and a nested .txt inside it.
    secret = tmp_path / "secret.txt"
    secret.write_text("SECRET_MARKER\n", encoding="utf-8")
    (wordlists / "sub").mkdir()
    (wordlists / "sub" / "nested.txt").write_text("NESTED_MARKER\n", encoding="utf-8")
    handler = context.routes[("/llm_guard/wordlists/preview", "POST")]

    result = _call(handler, body={"files": [fname]})

    assert result["code"] == 1, result
    assert "SECRET_MARKER" not in json.dumps(result, ensure_ascii=False)
    assert "NESTED_MARKER" not in json.dumps(result, ensure_ascii=False)
    assert str(wordlists) not in result["msg"]
    assert "wordlists/" in result["msg"]
    assert not plugin.config.save_calls


def test_wordlists_preview_rejects_non_string_and_symlink_escape(
    plugin_env,
) -> None:
    context, plugin, wordlists, tmp_path = plugin_env
    secret = tmp_path / "outside.txt"
    secret.write_text("SECRET_CONTENT\n", encoding="utf-8")
    (wordlists / "escape.txt").symlink_to(secret)
    handler = context.routes[("/llm_guard/wordlists/preview", "POST")]

    for bad in ["escape.txt", 123, None, ["good.txt"]]:
        result = _call(handler, body={"files": [bad]})
        assert result["code"] == 1, result
        assert "SECRET_CONTENT" not in json.dumps(result, ensure_ascii=False)


def test_wordlists_preview_allows_plain_txt_and_lists_only_safe_files(
    plugin_env,
) -> None:
    context, plugin, wordlists, tmp_path = plugin_env
    (wordlists / "good.txt").write_text("# comment\nsafe_word\n", encoding="utf-8")
    (wordlists / "meta.yaml").write_text("secret: 1\n", encoding="utf-8")
    (wordlists / "link.txt").symlink_to(tmp_path / "outside.txt")
    (tmp_path / "outside.txt").write_text("OUTSIDE\n", encoding="utf-8")
    (wordlists / "sub").mkdir()
    (wordlists / "sub" / "nested.txt").write_text("NESTED\n", encoding="utf-8")

    preview = _call(
        context.routes[("/llm_guard/wordlists/preview", "POST")],
        body={"files": ["good.txt"]},
    )
    assert preview["code"] == 0, preview
    assert [e["word"] for e in preview["data"]["entries"]] == ["safe_word"]
    assert preview["data"]["entries"][0]["source_file"] == "good.txt"

    listed = _call(context.routes[("/llm_guard/wordlists/files", "GET")])
    assert listed["code"] == 0, listed
    assert [f["name"] for f in listed["data"]["files"]] == ["good.txt"]


@pytest.mark.parametrize(
    ("key", "bad_value"),
    [
        ("llm_judge_timeout", 0),
        ("llm_judge_timeout", -1),
        ("llm_judge_timeout", 301),
        ("llm_block_confidence", -1),
        ("llm_block_confidence", 101),
        ("judge_cache_ttl", -1),
        ("judge_cache_ttl", 3601),
        ("judge_cache_size", -1),
        ("judge_cache_size", 100001),
        ("recent_chat_n", -1),
        ("recent_chat_n", 101),
        ("recent_group_m", 101),
        ("group_buffer_capacity", 9),
        ("group_buffer_capacity", 1001),
        ("record_retention_days", -1),
        ("record_retention_days", 36501),
        ("llm_judge_timeout", "0"),
        ("llm_judge_timeout", True),
    ],
)
def test_config_post_rejects_out_of_range_ints(
    plugin_env, key: str, bad_value: Any
) -> None:
    context, plugin, _, _ = plugin_env
    result = _call(context.routes[("/llm_guard/config", "POST")], body={key: bad_value})
    assert result["code"] == 1, result
    assert "允许范围" in result["msg"] or "期望整数" in result["msg"]
    assert key not in plugin.config
    assert plugin.config.save_calls == 0


def test_config_post_accepts_schema_boundaries(plugin_env) -> None:
    context, plugin, _, _ = plugin_env
    result = _call(
        context.routes[("/llm_guard/config", "POST")],
        body={
            "llm_judge_timeout": 1,
            "llm_block_confidence": 0,
            "judge_cache_ttl": 0,
            "judge_cache_size": 0,
            "group_buffer_capacity": 10,
            "record_retention_days": 0,
        },
    )
    assert result["code"] == 0, result
    assert plugin.config["llm_judge_timeout"] == 1
    assert plugin.config.save_calls == 1


def test_config_from_config_clamps_to_schema_bounds() -> None:
    cfg = Config.from_config(
        {
            "llm_judge_timeout": 0,
            "llm_block_confidence": 999,
            "judge_cache_ttl": -5,
            "judge_cache_size": 10**9,
            "recent_chat_n": -1,
            "recent_group_m": 1000,
            "group_buffer_capacity": 1,
            "record_retention_days": -100,
        }
    )
    assert cfg.llm_judge_timeout == 30
    assert cfg.llm_block_confidence == 75
    assert cfg.judge_cache_ttl == 300
    assert cfg.judge_cache_size == 512
    assert cfg.recent_chat_n == 10
    assert cfg.recent_group_m == 8
    assert cfg.group_buffer_capacity == 50
    assert cfg.record_retention_days == 90


def test_wordlists_import_reloads_matcher_on_malformed_item(plugin_env) -> None:
    context, plugin, _, _ = plugin_env
    result = _call(
        context.routes[("/llm_guard/wordlists/import", "POST")],
        body={
            "actions": [
                "not-a-dict",
                {"word": "good_word", "action": "add"},
                {"word": "", "action": "add"},
            ]
        },
    )
    assert result["code"] == 0, result
    assert result["data"]["added"] == 1
    assert result["data"]["errors"] == 2
    assert plugin.matcher.reload_calls == 1


@pytest.mark.parametrize(
    ("route", "method", "body"),
    [
        ("/llm_guard/config", "POST", {"llm_judge_timeout": 0}),
        ("/llm_guard/wordlists/preview", "POST", {"files": ["../secret.txt"]}),
        ("/llm_guard/wordlists/import", "POST", {"actions": "bad"}),
        ("/llm_guard/keyword_add", "POST", {"raw": "   "}),
        ("/llm_guard/record_delete", "POST", {}),
        ("/llm_guard/records", "GET", None),
        ("/llm_guard/record_status", "POST", {}),
    ],
)
def test_error_responses_include_status_error_and_keep_code_contract(
    plugin_env, route: str, method: str, body: Any
) -> None:
    context, _, _, _ = plugin_env
    result = _call(context.routes[(route, method)], body=body)
    assert result["code"] == 1
    assert result["status"] == "error"
    assert isinstance(result.get("message"), str) and result["message"]
    assert result["msg"] == result["message"]


def test_success_response_keeps_code_zero_without_error_status(plugin_env) -> None:
    context, _, _, _ = plugin_env
    result = _call(context.routes[("/llm_guard/config", "GET")])
    assert result["code"] == 0
    assert result["msg"] == "ok"
    assert "status" not in result


@pytest.mark.parametrize(
    ("route", "method", "body"),
    [
        ("/llm_guard/keyword_del", "POST", {}),
        ("/llm_guard/config", "POST", {"llm_judge_timeout": "not-an-int"}),
        ("/llm_guard/wordlists/preview", "POST", {"files": []}),
        ("/llm_guard/wordlists/import", "POST", {}),
    ],
)
def test_all_error_routes_expose_bridge_message(
    plugin_env, route: str, method: str, body: Any
) -> None:
    """Bridge reads `status == "error"` plus `message`, not `msg`."""
    context, _, _, _ = plugin_env
    result = _call(context.routes[(route, method)], body=body)
    assert result["code"] == 1
    assert result["status"] == "error"
    assert isinstance(result.get("message"), str) and result["message"]
    assert result["msg"] == result["message"]

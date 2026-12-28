"""Web 后端 API 模块。

向 AstrBot Web 面板暴露一组 REST 风格端点，供前端 bridge 调用，覆盖：

- 违规记录：分页列表 / 群统计 / 24h 计数 / 详情 / 状态变更 / 删除
- 关键词：列表 / 新增（自动重载匹配器） / 删除（自动重载匹配器）
- 配置：读取全部 / 部分更新（仅允许白名单内 key，落盘）
- 指标：运行计数器快照（只读，无 PII）

约定：
- 所有端点统一返回 ``{"code": 0, "data": ..., "msg": "ok"}``；
  异常时返回 ``{"code": 1, "status": "error", "message": "<错误信息>", "msg": "<错误信息>"}``，
  同时满足 AstrBot 前端 bridge 读取 ``status: "error"`` / ``message`` 的约定
  并保留旧 ``msg`` 字段。
- 路由前缀为 ``/llm_guard``，前端 ``bridge.apiGet("records")``
  会被 AstrBot 转发到 ``/api/v1/plugins/extensions/llm_guard/records``。
- 为规避 AstrBot 路由对 path 参数的兼容差异，id 统一走 query / POST body 传递，
  不使用 ``<int:rid>`` 形式的路径参数。
- handler 全部为 ``async def``，内部用 ``astrbot.api.web`` 的 ``request`` 代理取参、
  ``json_response`` 返回。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.util import get_astrbot_plugin_data_path
from astrbot.api.web import json_response, request

from .config import Config
from .metrics import metrics
from .schema_bounds import INT_BOUNDS
from .utils import parse_keyword_input

__all__ = ["register_routes", "ALLOWED_CONFIG_KEYS"]

# Wordlist import is restricted to plain .txt basenames directly inside wordlists/.
_WORDLIST_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_ALLOWED_WORDLIST_SUFFIXES: frozenset[str] = frozenset({".txt"})
_INVALID_WORDLIST_MSG = (
    "Invalid wordlist filename (only plain .txt files inside wordlists/ are allowed)"
)


# 允许通过 POST /config 修改的配置 key 集合，与 _conf_schema.json 的 20 项一一对应。
ALLOWED_CONFIG_KEYS: set[str] = {
    "enabled",
    "audit_group_only",
    "admin_exempt",
    "whitelist_users",
    "keyword_block_enabled",
    "llm_judge_enabled",
    # v1.0.3 新增 5 项：双开关拆分 / 置信度阈值 / 判定缓存 / 关键词词边界。
    "llm_fallback_enabled",
    "llm_block_confidence",
    "judge_cache_ttl",
    "judge_cache_size",
    "keyword_word_boundary",
    "recent_chat_n",
    "recent_group_m",
    "llm_provider_id",
    "llm_judge_system_prompt",
    "llm_judge_timeout",
    "block_notify_user",
    "block_notify_text",
    "group_buffer_capacity",
    "record_retention_days",
}

# 各配置 key 期望的基础类型，用于 POST /config 的宽容校验与类型归一。
# bool 必须单独判断（bool 是 int 子类，需在 int 之前判定）。
_CONFIG_KEY_TYPES: dict[str, type] = {
    "enabled": bool,
    "audit_group_only": bool,
    "admin_exempt": bool,
    "whitelist_users": list,
    "keyword_block_enabled": bool,
    "llm_judge_enabled": bool,
    "llm_fallback_enabled": bool,
    "llm_block_confidence": int,
    "judge_cache_ttl": int,
    "judge_cache_size": int,
    "keyword_word_boundary": bool,
    "recent_chat_n": int,
    "recent_group_m": int,
    "llm_provider_id": str,
    "llm_judge_system_prompt": str,
    "llm_judge_timeout": int,
    "block_notify_user": bool,
    "block_notify_text": str,
    "group_buffer_capacity": int,
    "record_retention_days": int,
}

# Inclusive integer bounds loaded from _conf_schema.json, shared with Config.
_CONFIG_INT_BOUNDS: dict[str, tuple[int, int]] = INT_BOUNDS


def _wordlists_dir() -> Path:
    """Return the resolved base directory for wordlist .txt files."""
    return (
        Path(get_astrbot_plugin_data_path()) / "astrbot_plugin_llm_guard" / "wordlists"
    ).resolve()


def _resolve_wordlist_file(fname: Any) -> Path:
    """Validate a wordlist filename and resolve it strictly inside wordlists_dir.

    Rejects path separators, ``..`` segments, non-whitelisted suffixes, symlink
    escapes, and anything that is not a regular file. The returned path is safe
    to open for reading.

    Args:
        fname: User-supplied wordlist filename.

    Returns:
        Resolved path of an existing regular .txt file inside wordlists_dir.

    Raises:
        ValueError: Filename is invalid or points outside wordlists_dir.
    """
    if not isinstance(fname, str) or not fname:
        raise ValueError(_INVALID_WORDLIST_MSG)
    if "/" in fname or "\\" in fname or "\x00" in fname or fname in (".", ".."):
        raise ValueError(_INVALID_WORDLIST_MSG)
    if not _WORDLIST_NAME_RE.fullmatch(fname):
        raise ValueError(_INVALID_WORDLIST_MSG)
    if Path(fname).suffix.lower() not in _ALLOWED_WORDLIST_SUFFIXES:
        raise ValueError(_INVALID_WORDLIST_MSG)
    base = _wordlists_dir()
    fp = (base / fname).resolve()
    if not fp.is_relative_to(base) or fp.parent != base:
        raise ValueError(_INVALID_WORDLIST_MSG)
    if fp.is_symlink() or not fp.is_file():
        raise ValueError(_INVALID_WORDLIST_MSG)
    return fp


def _coerce_config_value(key: str, value: Any) -> Any:
    """对 POST /config 入参做宽容类型转换。

    按各 key 的期望类型归一：bool / int / list / str；整数还须落在
    ``_conf_schema.json`` 声明的 ``[minimum, maximum]`` 内。
    无法合理转换或越界时抛出 ``ValueError``，由调用方返回 code=1。

    Args:
        key: 配置 key，调用方已确保在白名单内。
        value: 前端传入的原始值。

    Returns:
        归一后的值（bool / int / list[str] / str）。

    Raises:
        ValueError: 值无法转换为期望类型或超出允许范围。
    """
    expected = _CONFIG_KEY_TYPES[key]

    if expected is bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            s = value.strip().lower()
            if s in ("true", "1", "yes", "on", "y"):
                return True
            if s in ("false", "0", "no", "off", "n"):
                return False
            raise ValueError(f"{key} 期望布尔值，无法解析: {value!r}")
        raise ValueError(f"{key} 期望布尔值，得到 {type(value).__name__}")

    if expected is int:
        # 显式排除 bool（bool 是 int 子类），避免 True 被当作 1。
        if isinstance(value, bool):
            raise ValueError(f"{key} 期望整数，不应为布尔值")
        result: int
        if isinstance(value, int):
            result = value
        elif isinstance(value, float) and value.is_integer():
            result = int(value)
        elif isinstance(value, str):
            s = value.strip()
            if not s:
                raise ValueError(f"{key} 期望整数，得到空字符串")
            try:
                result = int(s)
            except ValueError as exc:
                raise ValueError(f"{key} 期望整数，无法解析: {value!r}") from exc
        else:
            raise ValueError(f"{key} 期望整数，得到 {type(value).__name__}")
        bounds = _CONFIG_INT_BOUNDS.get(key)
        if bounds is not None and not (bounds[0] <= result <= bounds[1]):
            raise ValueError(f"{key} 超出允许范围 [{bounds[0]}, {bounds[1]}]: {result}")
        return result

    if expected is list:
        if isinstance(value, list):
            return [str(item) for item in value if item is not None]
        raise ValueError(f"{key} 期望列表，得到 {type(value).__name__}")

    # str
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return str(value)


async def _reload_matcher(plugin: Any) -> None:
    """从存储重新加载关键词并热重载匹配器。

    不依赖 plugin 上任何私有方法：直接 ``list_keywords()`` 取 ``[(id, word, is_regex)]``，
    组装为 ``[(word, bool(is_regex))]`` 后调用 ``plugin.matcher.reload(...)``。
    词边界策略经 ``Config.from_config(plugin.config)`` 宽容读取（与 main.py 一致），
    以 ``word_boundary`` 传入 reload，使配置变更即时作用于匹配策略。
    任何环节异常仅告警，不阻断 HTTP 响应（增删本身已落库）。
    """
    try:
        cfg = Config.from_config(plugin.config)
        kws = await plugin.storage.list_keywords()
        pairs = [(word, bool(is_regex)) for _id, word, is_regex in kws]
        plugin.matcher.reload(pairs, word_boundary=cfg.keyword_word_boundary)
        logger.info(f"llm_guard 关键词热重载完成，共 {len(pairs)} 项")
    except Exception as e:  # noqa: BLE001 - 重载失败不应影响已落库的增删结果
        logger.warning(f"llm_guard 关键词热重载失败: {e}")


def register_routes(context: Any, plugin: Any) -> None:
    """向 AstrBot 注册本插件全部 Web API 端点。

    Args:
        context: 插件 Context，提供 ``register_web_api(route, handler, methods, desc)``。
        plugin: 插件实例，提供 ``storage`` / ``config`` / ``matcher`` 属性。
    """
    PREFIX = "/llm_guard"

    async def _records() -> Any:
        """GET records — 违规记录分页列表。

        query: page(默认1), page_size(默认20), group_id?, status?, reason_type?,
               start?(ms), end?(ms)。
        """
        try:
            page = int(request.query.get("page", "1"))
            page_size = int(request.query.get("page_size", "20"))
            group_id = request.query.get("group_id") or None
            status = request.query.get("status") or None
            reason_type = request.query.get("reason_type") or None
            start_ts = (
                int(request.query["start"]) if request.query.get("start") else None
            )
            end_ts = int(request.query["end"]) if request.query.get("end") else None
            rows, total = await plugin.storage.list_violations(
                page, page_size, group_id, status, reason_type, start_ts, end_ts
            )
            return json_response(
                {"code": 0, "data": {"rows": rows, "total": total}, "msg": "ok"}
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /records 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _records_stats() -> Any:
        """GET records/stats — 各群违规计数 + 近 24h 违规总数。"""
        try:
            groups = await plugin.storage.group_stats()
            recent_24h = await plugin.storage.count_recent(24)
            return json_response(
                {
                    "code": 0,
                    "data": {"groups": groups, "recent_24h": recent_24h},
                    "msg": "ok",
                }
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /records/stats 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _record_detail() -> Any:
        """GET record — 单条违规记录详情。query: rid。"""
        try:
            rid_raw = request.query.get("rid")
            if not rid_raw:
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "缺少参数 rid",
                        "msg": "缺少参数 rid",
                    }
                )
            rid = int(rid_raw)
            row = await plugin.storage.get_violation(rid)
            if row is None:
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": f"记录不存在: rid={rid}",
                        "msg": f"记录不存在: rid={rid}",
                    }
                )
            return json_response({"code": 0, "data": row, "msg": "ok"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /record 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _record_status() -> Any:
        """POST record_status — 更新违规记录状态。body: {rid, status, note?}。"""
        try:
            data = await request.json(default={})
            rid_raw = data.get("rid")
            status = data.get("status")
            note = data.get("note")
            if rid_raw is None or status is None:
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "缺少参数 rid 或 status",
                        "msg": "缺少参数 rid 或 status",
                    }
                )
            rid = int(rid_raw)
            await plugin.storage.update_violation_status(rid, status, note)
            return json_response(
                {"code": 0, "data": {"rid": rid, "status": status}, "msg": "ok"}
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /record_status 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _record_delete() -> Any:
        """POST record_delete — 删除违规记录。body: {rid}。"""
        try:
            data = await request.json(default={})
            rid_raw = data.get("rid")
            if rid_raw is None:
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "缺少参数 rid",
                        "msg": "缺少参数 rid",
                    }
                )
            rid = int(rid_raw)
            await plugin.storage.delete_violation(rid)
            return json_response({"code": 0, "data": {"rid": rid}, "msg": "ok"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /record_delete 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _keywords() -> Any:
        """GET keywords — 关键词列表。返回 [{id, keyword, is_regex}, ...]。"""
        try:
            kws = await plugin.storage.list_keywords()
            rows = [
                {"id": kid, "keyword": word, "is_regex": bool(is_regex)}
                for kid, word, is_regex in kws
            ]
            return json_response({"code": 0, "data": {"rows": rows}, "msg": "ok"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /keywords 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _keyword_add() -> Any:
        """POST keyword_add — 新增关键词并热重载匹配器。body: {raw}。

        raw 经 ``parse_keyword_input`` 解析为 ``(word, is_regex)``；
        若关键词已存在则 ``added=False``，仍返回解析后的 word/is_regex。
        """
        try:
            data = await request.json(default={})
            raw = data.get("raw")
            if not raw or not isinstance(raw, str):
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "缺少或非法参数 raw",
                        "msg": "缺少或非法参数 raw",
                    }
                )
            word, is_regex = parse_keyword_input(raw)
            if not word:
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "解析后的关键词为空",
                        "msg": "解析后的关键词为空",
                    }
                )
            added = await plugin.storage.add_keyword(word, is_regex)
            # 无论是否新增，都重载一次匹配器，保证内存与库一致。
            await _reload_matcher(plugin)
            return json_response(
                {
                    "code": 0,
                    "data": {"added": added, "keyword": word, "is_regex": is_regex},
                    "msg": "ok",
                }
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /keyword_add 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _keyword_del() -> Any:
        """POST keyword_del — 删除关键词并热重载匹配器。body: {raw}（与 add 对称）。

        ``raw`` 经 ``parse_keyword_input`` 解析后删除，因此 ``/foo/``
        可正确删除以 ``/foo/`` 形式添加的正则关键词。
        同时兼容旧的 ``{keyword}`` 字段作为回退。
        """
        try:
            data = await request.json(default={})
            raw = data.get("raw")
            if not raw or not isinstance(raw, str):
                # 回退兼容旧字段名 keyword
                raw = data.get("keyword")
            if not raw or not isinstance(raw, str):
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "缺少或非法参数 raw（或 keyword）",
                        "msg": "缺少或非法参数 raw（或 keyword）",
                    }
                )
            keyword, _is_regex = parse_keyword_input(raw)
            if not keyword:
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "解析后的关键词为空",
                        "msg": "解析后的关键词为空",
                    }
                )
            removed = await plugin.storage.remove_keyword(keyword)
            await _reload_matcher(plugin)
            return json_response({"code": 0, "data": {"removed": removed}, "msg": "ok"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /keyword_del 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _config_get() -> Any:
        """GET config — 读取全部 20 项配置。"""
        try:
            cfg = plugin.config
            data = {key: cfg.get(key) for key in ALLOWED_CONFIG_KEYS}
            return json_response({"code": 0, "data": data, "msg": "ok"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /config GET 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _config_post() -> Any:
        """POST config — 部分更新配置。body: dict，仅白名单内 key 生效。

        逐 key 做宽容类型转换；任意 key 转换失败则整体拒绝（code=1，不落盘）。
        全部合法后写入 ``plugin.config`` 并 ``save_config()`` 落盘。
        未知 key 被忽略并在 msg 中提示。
        """
        try:
            body = await request.json(default={})
            if not isinstance(body, dict):
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "请求体应为 JSON 对象",
                        "msg": "请求体应为 JSON 对象",
                    }
                )
            unknown = [k for k in body if k not in ALLOWED_CONFIG_KEYS]
            known = {k: v for k, v in body.items() if k in ALLOWED_CONFIG_KEYS}

            # 先全部转换，任一失败则不落盘，保证原子性。
            coerced: dict[str, Any] = {}
            for key, value in known.items():
                coerced[key] = _coerce_config_value(key, value)

            # 全部合法，写回并落盘。
            cfg = plugin.config
            for key, value in coerced.items():
                cfg[key] = value
            cfg.save_config()

            # 词边界开关本次有变更：即时重建匹配器使新策略生效。
            # _reload_matcher 内部已兜底异常（仅 logger.warning），失败不影响配置保存的成功响应。
            if "keyword_word_boundary" in coerced:
                await _reload_matcher(plugin)

            msg = "ok"
            if unknown:
                msg = f"已忽略未知字段: {', '.join(unknown)}"
            return json_response(
                {"code": 0, "data": {"updated_keys": list(coerced.keys())}, "msg": msg}
            )
        except ValueError as e:  # 类型转换失败：返回明确提示，不落盘。
            logger.warning(f"llm_guard web /config POST 类型校验失败: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /config POST 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    # ------------------------------------------------------------------
    # 可观测性指标（v1.0.3）
    # ------------------------------------------------------------------
    async def _metrics() -> Any:
        """GET metrics — 进程级运行计数器快照（只读）。

        返回 ``metrics.snapshot()``：各路径计数 + started_at/uptime_seconds/ratios。
        只含计数器与派生比率，**不含任何 raw_text/PII**。
        """
        try:
            return json_response({"code": 0, "data": metrics.snapshot(), "msg": "ok"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /metrics 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    # ------------------------------------------------------------------
    # 词库文件批量导入（v1.0.2）
    # ------------------------------------------------------------------
    async def _wordlists_files() -> Any:
        """GET wordlists/files — 列出 wordlists 目录下 .txt 文件及行数统计。"""
        try:
            wordlists_dir = _wordlists_dir()
            if not wordlists_dir.is_dir():
                return json_response({"code": 0, "data": {"files": []}, "msg": "ok"})
            files: list[dict[str, Any]] = []
            for entry in sorted(wordlists_dir.iterdir(), key=lambda e: e.name.lower()):
                name = entry.name
                try:
                    fp = _resolve_wordlist_file(name)
                except ValueError:
                    continue
                try:
                    size = fp.stat().st_size
                except OSError:
                    size = 0
                try:
                    with open(fp, encoding="utf-8") as fh:
                        lines = fh.readlines()
                    effective = [
                        ln
                        for ln in lines
                        if ln.strip() and not ln.strip().startswith("#")
                    ]
                    files.append(
                        {"name": name, "size": size, "line_count": len(effective)}
                    )
                except (OSError, UnicodeDecodeError) as e:
                    files.append(
                        {
                            "name": name,
                            "size": size,
                            "line_count": 0,
                            "error": str(e),
                        }
                    )
            return json_response({"code": 0, "data": {"files": files}, "msg": "ok"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /wordlists/files 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _wordlists_preview() -> Any:
        """POST wordlists/preview — 预览导入结果，去重并标记 new/exists/conflict。"""
        try:
            body = await request.json(default={})
            file_names = body.get("files", [])
            if not isinstance(file_names, list) or not file_names:
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "缺少或非法参数 files（应为非空数组）",
                        "msg": "缺少或非法参数 files（应为非空数组）",
                    }
                )
            # 第一遍扫描：收集所有词及其来源文件（按指定文件名列表）。
            word_sources: dict[str, str] = {}
            for fname in file_names:
                try:
                    fp = _resolve_wordlist_file(fname)
                except ValueError as exc:
                    logger.warning("llm_guard 词库预览: 拒绝非法文件名")
                    return json_response(
                        {
                            "code": 1,
                            "status": "error",
                            "message": str(exc),
                            "msg": str(exc),
                        }
                    )
                try:
                    with open(fp, encoding="utf-8") as fh:
                        for raw in fh:
                            word = raw.strip()
                            if not word or word.startswith("#"):
                                continue
                            if word not in word_sources:
                                word_sources[word] = fname
                except (OSError, UnicodeDecodeError) as e:
                    logger.warning(f"llm_guard 词库预览: 读取词库文件失败: {e}")
            # 查库中的现有关键词。
            existing_rows = await plugin.storage.list_keywords()
            # {(keyword, is_regex), ...}
            existing_map: dict[str, tuple[int, bool]] = {
                kw: (kid, bool(is_regex)) for kid, kw, is_regex in existing_rows
            }
            entries: list[dict[str, Any]] = []
            for word in sorted(word_sources.keys(), key=str.lower):
                source_file = word_sources[word]
                if word in existing_map:
                    kid, is_regex = existing_map[word]
                    if is_regex:
                        status = "conflict"
                    else:
                        status = "exists"
                    entries.append(
                        {
                            "word": word,
                            "source_file": source_file,
                            "status": status,
                            "existing_id": kid,
                            "existing_is_regex": is_regex,
                        }
                    )
                else:
                    entries.append(
                        {
                            "word": word,
                            "source_file": source_file,
                            "status": "new",
                        }
                    )
            return json_response({"code": 0, "data": {"entries": entries}, "msg": "ok"})
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /wordlists/preview 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    async def _wordlists_import() -> Any:
        """POST wordlists/import — 执行批量导入动作。body: {"actions": [...]}。"""
        try:
            body = await request.json(default={})
            actions = body.get("actions", [])
            if not isinstance(actions, list) or not actions:
                return json_response(
                    {
                        "code": 1,
                        "status": "error",
                        "message": "缺少或非法参数 actions（应为非空数组）",
                        "msg": "缺少或非法参数 actions（应为非空数组）",
                    }
                )
            added = 0
            skipped = 0
            overwritten = 0
            errors = 0
            error_details: list[dict[str, str]] = []
            mutated = False
            for item in actions:
                if not isinstance(item, dict):
                    errors += 1
                    error_details.append(
                        {"word": "", "action": "", "reason": "无效的 action 元素"}
                    )
                    continue
                word = item.get("word")
                action = item.get("action")
                if (
                    not isinstance(word, str)
                    or not word.strip()
                    or action
                    not in (
                        "skip",
                        "add",
                        "overwrite",
                    )
                ):
                    errors += 1
                    error_details.append(
                        {
                            "word": word if isinstance(word, str) else "",
                            "action": action if isinstance(action, str) else "",
                            "reason": "无效的 word 或 action",
                        }
                    )
                    continue
                try:
                    if action == "skip":
                        skipped += 1
                    elif action == "add":
                        await plugin.storage.add_keyword(word, False)
                        added += 1
                        mutated = True
                    elif action == "overwrite":
                        await plugin.storage.remove_keyword(word)
                        await plugin.storage.add_keyword(word, False)
                        overwritten += 1
                        mutated = True
                except Exception as e:  # noqa: BLE001
                    errors += 1
                    error_details.append(
                        {"word": word, "action": action, "reason": str(e)}
                    )
            # 导入完成后热重载匹配器。
            if mutated:
                await _reload_matcher(plugin)
            result: dict[str, Any] = {
                "code": 0,
                "data": {
                    "added": added,
                    "skipped": skipped,
                    "overwritten": overwritten,
                    "errors": errors,
                },
                "msg": "ok",
            }
            if errors > 0:
                result["data"]["error_details"] = error_details
            return json_response(result)
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard web /wordlists/import 异常: {e}")
            return json_response(
                {"code": 1, "status": "error", "message": str(e), "msg": str(e)}
            )

    # 依次注册全部 14 个端点。
    context.register_web_api(f"{PREFIX}/records", _records, ["GET"], "违规记录分页列表")
    context.register_web_api(
        f"{PREFIX}/records/stats", _records_stats, ["GET"], "违规记录统计"
    )
    context.register_web_api(
        f"{PREFIX}/record", _record_detail, ["GET"], "违规记录详情"
    )
    context.register_web_api(
        f"{PREFIX}/record_status", _record_status, ["POST"], "更新违规记录状态"
    )
    context.register_web_api(
        f"{PREFIX}/record_delete", _record_delete, ["POST"], "删除违规记录"
    )
    context.register_web_api(f"{PREFIX}/keywords", _keywords, ["GET"], "关键词列表")
    context.register_web_api(
        f"{PREFIX}/keyword_add", _keyword_add, ["POST"], "新增关键词"
    )
    context.register_web_api(
        f"{PREFIX}/keyword_del", _keyword_del, ["POST"], "删除关键词"
    )
    context.register_web_api(f"{PREFIX}/config", _config_get, ["GET"], "读取插件配置")
    context.register_web_api(f"{PREFIX}/config", _config_post, ["POST"], "更新插件配置")
    context.register_web_api(f"{PREFIX}/metrics", _metrics, ["GET"], "运行指标快照")
    context.register_web_api(
        f"{PREFIX}/wordlists/files", _wordlists_files, ["GET"], "词库文件列表"
    )
    context.register_web_api(
        f"{PREFIX}/wordlists/preview",
        _wordlists_preview,
        ["POST"],
        "预览词库导入结果",
    )
    context.register_web_api(
        f"{PREFIX}/wordlists/import",
        _wordlists_import,
        ["POST"],
        "执行词库批量导入",
    )
    logger.info("llm_guard Web API 已注册（14 个端点）")

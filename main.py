"""LLM Guard 插件入口（main.py）。

GitHub: https://github.com/AnteriorTAg127/astrbot_plugin_llm_guard

本模块仅做编排：在 ``on_llm_request`` 钩子内调用审查链路、用群消息监听器
维护群聊原始消息环形缓冲、提供 ``/llm_guard`` 管理员指令组，并在初始化时
注册 Web API。所有业务逻辑分落在 ``llm_guard`` 子包各模块中，本文件不内联
审查算法。

审查链路总览（v1.0.3，详见 prd.md §3.1）：
    群消息到达 → 监听器写入群缓冲（不阻断）
    若触发 LLM → on_llm_request 钩子调用 audit()：
        前置豁免（enabled / 仅群聊 / 管理员 / 白名单）→ 空文本短路放行
        关键词命中：
            复核开（llm_judge_enabled）→ LLM 盲审复核（先查判定缓存）：
                合规或低置信拒绝 → 放行并写 keyword_cleared 记录
                不合规且置信度≥阈值 → 阻断，reason_type="keyword_llm"
            复核关 → 直接阻断，reason_type="keyword"
        关键词未命中：
            兜底开（llm_fallback_enabled）→ LLM 兜底判定（先查判定缓存）
            兜底关（默认）→ 直接放行，不消耗 LLM
    各路径计数汇入进程级 metrics，经 status 指令与 GET /metrics 可观测。
    任何异常均放行，绝不拖垮原 LLM 流程。
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from astrbot.api import logger
from astrbot.api.event import AstrMessageEvent, MessageEventResult, filter
from astrbot.api.star import Context, Star
from astrbot.api.util import get_astrbot_plugin_data_path

from .llm_guard.auditor import audit
from .llm_guard.config import (
    DEFAULT_JUDGE_CACHE_TTL,
    DEFAULT_LLM_JUDGE_SYSTEM_PROMPT,
    LEGACY_DEFAULT_JUDGE_CACHE_TTL,
    LEGACY_DEFAULT_LLM_JUDGE_SYSTEM_PROMPT,
    Config,
)
from .llm_guard.group_buffer import GroupBuffer
from .llm_guard.matcher import KeywordMatcher
from .llm_guard.metrics import metrics
from .llm_guard.storage import Storage
from .llm_guard.utils import now_ms, parse_keyword_input


class LLMGuardPlugin(Star):
    """LLM Guard 插件主类。

    职责：编排审查钩子、群消息缓冲、管理员指令组与 Web API 注册。
    业务逻辑（配置/存储/匹配/审查/上下文缓冲）由各依赖模块承担。

    Attributes:
        context: AstrBot 上下文，用于调用 llm_generate、conversations 等。
        config: AstrBotConfig（dict 子类），含 _conf_schema.json 全部 key；
            通过 ``Config.from_config(self.config)`` 转为类型安全的运行时视图。
        storage: SQLite 持久化封装，在 ``initialize`` 中创建。
        matcher: 关键词匹配器，在 ``initialize`` 中按 storage 现有关键词构造。
        group_buffer: 群聊原始消息环形缓冲，在 ``initialize`` 中按配置容量创建。
    """

    def __init__(self, context: Context, config=None) -> None:
        """构造插件实例。

        异步初始化放在 :meth:`initialize`，框架会在加载插件后调用它。

        Args:
            context: AstrBot 上下文。
            config: AstrBotConfig（dict 子类）；为 ``None`` 时退化为空 dict。
        """
        super().__init__(context)
        self.config = config if config is not None else {}
        # 以下对象在 initialize 中真正创建，此处先置 None 占位。
        self.storage: Storage | None = None
        self.matcher: KeywordMatcher | None = None
        self.group_buffer: GroupBuffer | None = None

    async def initialize(self) -> None:
        """异步初始化：建库、加载配置与关键词、清理过期记录、注册 Web API。

        任何单步异常都仅记日志并尽量继续，避免阻塞插件加载。
        """
        # 1. 解析并确保数据目录存在。
        data_dir = Path(get_astrbot_plugin_data_path()) / "astrbot_plugin_llm_guard"
        data_dir.mkdir(parents=True, exist_ok=True)
        # Create wordlist import directory (idempotent)
        (data_dir / "wordlists").mkdir(parents=True, exist_ok=True)
        db_path = data_dir / "records.db"

        # 2. 初始化 SQLite 存储（建表 + 建索引，幂等）。
        self.storage = Storage(str(db_path))
        await self.storage.init()

        # 3. 一次性默认配置迁移（v1.0.3）：仅当保存值**精确等于**旧默认串/旧 TTL
        #    时升级，任何自定义值绝不动；失败仅日志，不影响初始化。
        try:
            saved = (
                self.config.get("llm_judge_system_prompt")
                if isinstance(self.config, dict)
                else None
            )
            migrated = False
            if saved == LEGACY_DEFAULT_LLM_JUDGE_SYSTEM_PROMPT:
                self.config["llm_judge_system_prompt"] = DEFAULT_LLM_JUDGE_SYSTEM_PROMPT
                migrated = True
                logger.info(
                    "llm_guard: 检测到旧版默认判定 prompt,已升级为 v1.0.3 盲审版"
                )
            # 旧版 judge_cache_ttl 默认 300s；仅迁移仍为精确 300 的存量配置，
            # 不覆盖用户显式设置的其它 TTL（显式设为 300 与旧默认不可区分，属一次性迁移取舍）。
            if isinstance(self.config, dict):
                if "judge_cache_ttl" not in self.config:
                    self.config["judge_cache_ttl"] = DEFAULT_JUDGE_CACHE_TTL
                    migrated = True
                saved_ttl = self.config.get("judge_cache_ttl")
                if (
                    isinstance(saved_ttl, int)
                    and not isinstance(saved_ttl, bool)
                    and saved_ttl == LEGACY_DEFAULT_JUDGE_CACHE_TTL
                ):
                    self.config["judge_cache_ttl"] = DEFAULT_JUDGE_CACHE_TTL
                    migrated = True
                    logger.info(
                        "llm_guard: 检测到旧版默认判定缓存 TTL=300s,已升级为 60s"
                    )
            if migrated:
                save = getattr(self.config, "save_config", None)
                if callable(save):
                    save()
        except Exception as e:  # noqa: BLE001
            logger.warning(f"llm_guard 存量默认配置迁移失败(不影响使用): {e}")

        # 4. 读取运行时配置视图。
        cfg = Config.from_config(self.config)

        # 5. 创建群聊原始消息环形缓冲。
        self.group_buffer = GroupBuffer(cfg.group_buffer_capacity)

        # 6. 按 storage 中现有关键词构造匹配器（空列表也无妨；穿入词边界策略）。
        self.matcher = KeywordMatcher(
            await self._load_keywords(), word_boundary=cfg.keyword_word_boundary
        )

        # 7. 清理超过保留期的违规记录：失败仅日志，不影响插件可用性。
        try:
            await self.storage.clear_expired(now_ms(), cfg.record_retention_days)
        except Exception as e:  # noqa: BLE001 - 清理失败不应阻断初始化
            logger.warning(f"llm_guard 清理过期违规记录失败: {e}")

        # 8. 注册 Web API（panel/前端通过这些路由读写数据与配置）。
        try:
            from .llm_guard.web_api import register_routes

            register_routes(self.context, self)
        except Exception as e:  # noqa: BLE001 - Web API 注册失败不应阻断插件
            logger.warning(f"llm_guard 注册 Web API 失败: {e}")

        logger.info("astrbot_plugin_llm_guard 初始化完成")

    # ------------------------------------------------------------------
    # 群消息监听器：写入群聊原始消息环形缓冲
    # ------------------------------------------------------------------
    @filter.event_message_type(filter.EventMessageType.ALL)
    async def on_message(self, event: AstrMessageEvent) -> None:
        """监听全部消息，仅把群聊原始文本写入环形缓冲。

        设计要点：
        - 仅群聊记录（私聊跳过）；空文本不记；
        - 跳过以 ``/llm_guard`` 开头的管理员指令，避免敏感信息经群缓冲
          泄露到 LLM Provider 的审查 prompt 中；
        - 任何异常都吞掉 + 日志，绝不影响消息主流程；
        - 不 yield、不 stop_event，让消息继续传播给后续处理器/钩子。
        """
        try:
            # 私聊不入群缓冲。
            if event.is_private_chat():
                return
            group_id = event.get_group_id()
            if not group_id:
                return
            group_key = f"{event.get_platform_name()}:{group_id}"
            sender = event.get_sender_name() or ""
            text = event.message_str or ""
            # 空文本无上下文价值，跳过。
            # 跳过 /llm_guard 管理员指令，不记录到缓冲中送往 LLM Provider。
            if text.strip() and not text.strip().startswith("/llm_guard"):
                self.group_buffer.record(group_key, sender, text)
        except Exception as e:  # noqa: BLE001 - 缓冲写入绝不能拖垮消息流
            logger.warning(f"llm_guard 群缓冲写入异常: {e}")

    # ------------------------------------------------------------------
    # LLM 请求钩子：审查核心
    # ------------------------------------------------------------------
    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req) -> None:
        """在消息进入 LLM 调用前做内容审查。

        钩子签名固定为 ``(self, event, req)``：钩子内**不能 yield**，
        发提示用 ``await event.send(...)``，阻断用 ``event.stop_event()``。

        安全原则：顶层 try/except 兜底，任何审查异常都放行原 LLM 流程，
        绝不因插件自身错误导致机器人无法回复。
        """
        try:
            cfg = Config.from_config(self.config)
            result = await audit(
                event,
                self.context,
                cfg,
                self.storage,
                self.matcher,
                self.group_buffer,
            )
            if not result.blocked:
                if result.keyword_cleared_by_llm:
                    # 关键词命中但 LLM 复核通过：写一条"LLM复核放行"记录 + 日志
                    record = self._build_record(
                        event,
                        result,
                        reason_type="keyword_cleared",
                        status="handled",
                        note="关键词命中，LLM 复核通过，已放行",
                    )
                    try:
                        await self.storage.add_violation(record)
                    except Exception as e:
                        logger.warning(f"llm_guard 写LLM复核放行记录失败: {e}")
                    logger.info(
                        f"llm_guard LLM复核放行: keyword={result.matched_keyword!r} "
                        f"llm_reason={result.llm_reason!r} "
                        f"sender={record['sender_id']} text={result.raw_text!r}"
                    )
                # 未阻断（含放行与被豁免跳过）：原 LLM 流程继续，不 stop。
                return

            # --- 阻断处理 ---
            # 1. 持久化一条违规记录（落盘失败仅日志，不回滚阻断动作）。
            record = self._build_record(
                event,
                result,
                reason_type=result.reason_type or "",
                status="pending",
                note="",
            )
            try:
                await self.storage.add_violation(record)
            except Exception as e:  # noqa: BLE001 - 记录失败不阻断拦截
                logger.warning(f"llm_guard 写违规记录失败: {e}")

            # 2. 给用户一条简短提示（开关 + 文案均可配）。
            if cfg.block_notify_user and cfg.block_notify_text:
                try:
                    await event.send(event.plain_result(cfg.block_notify_text))
                except Exception as e:  # noqa: BLE001 - 提示发送失败不阻断拦截
                    logger.warning(f"llm_guard 发送阻断提示失败: {e}")

            # 3. 停止事件传播，阻断原 LLM 调用。
            event.stop_event()
        except Exception as e:  # noqa: BLE001 - 顶层兜底：异常时一律放行
            logger.error(f"llm_guard on_llm_request 钩子异常，放行: {e}", exc_info=True)
            # 不 stop_event —— 异常时放行原 LLM 流程。

    # ------------------------------------------------------------------
    # 管理员指令组：/llm_guard
    # ------------------------------------------------------------------
    @filter.command_group("llm_guard")
    @filter.permission_type(filter.PermissionType.ADMIN)
    def llm_guard(self) -> None:
        """``/llm_guard`` 指令组占位。

        指令组本身仅作命名空间，无逻辑；实际子指令通过
        ``@llm_guard.command(...)`` 注册为下方的方法。指令组与所有子指令
        均限定管理员权限。
        """

    @llm_guard.command("help")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def cmd_help(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """显示子指令帮助。"""
        help_text = (
            "LLM Guard 指令组：\n"
            "/llm_guard status — 查看开关与统计\n"
            "/llm_guard on — 开启审查\n"
            "/llm_guard off — 关闭审查\n"
            "/llm_guard judge on — 开启关键词命中后 LLM 复核\n"
            "/llm_guard judge off — 关闭关键词命中后 LLM 复核\n"
            "/llm_guard kw list — 列出关键词\n"
            "/llm_guard kw add <word> — 添加关键词（/.../ 视为正则）\n"
            "/llm_guard kw del <word> — 删除关键词\n"
            "/llm_guard reload — 重载关键词缓存"
        )
        yield event.plain_result(help_text)

    @llm_guard.command("status")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def cmd_status(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """查看当前开关、上下文条数配置、Provider 与统计。"""
        cfg = Config.from_config(self.config)
        try:
            recent_24h = await self.storage.count_recent(24)
        except Exception as e:  # noqa: BLE001 - 统计失败不致命
            logger.warning(f"llm_guard 统计近24h违规失败: {e}")
            recent_24h = -1
        kw_count = self.matcher.keywords_count() if self.matcher else 0
        # 判定缓存展示：ttl 或 size 任一 ≤0 即视为禁用。
        if cfg.judge_cache_ttl > 0 and cfg.judge_cache_size > 0:
            cache_text = f"{cfg.judge_cache_ttl}s / 容量 {cfg.judge_cache_size}"
        else:
            cache_text = "已禁用"
        # metrics 快照（比率的除零保护由 snapshot 内部处理，直接格式化即可）。
        try:
            snap = metrics.snapshot()
            ratios = snap["ratios"]
            stats_text = (
                f"  LLM 调用率 = {ratios['llm_call_rate']:.2%}\n"
                f"  缓存命中率(不含并发合并) = {ratios['cache_hit_rate']:.2%}\n"
                f"  审查消息数 audited_total = {snap.get('audited_total', 0)}\n"
                f"  LLM 新鲜调用 llm_calls = {snap.get('llm_calls', 0)}\n"
                f"  缓存命中 cache_hits = {snap.get('cache_hits', 0)}\n"
                f"  并发合并 single_flight_hits = {snap.get('single_flight_hits', 0)}"
            )
        except Exception as e:  # noqa: BLE001 - 统计不可用不应阻断 status 展示
            logger.warning(f"llm_guard 读取 metrics 快照失败: {e}")
            stats_text = (
                "  LLM 调用率 = 统计不可用\n"
                "  缓存命中率(不含并发合并) = 统计不可用\n"
                "  审查消息数 audited_total = 统计不可用\n"
                "  LLM 新鲜调用 llm_calls = 统计不可用\n"
                "  缓存命中 cache_hits = 统计不可用\n"
                "  并发合并 single_flight_hits = 统计不可用"
            )
        text = (
            "LLM Guard 状态：\n"
            f"  总开关 enabled = {cfg.enabled}\n"
            f"  关键词初筛 keyword_block_enabled = {cfg.keyword_block_enabled}\n"
            f"  关键词复核 llm_judge_enabled = {cfg.llm_judge_enabled}\n"
            f"  LLM 兜底 llm_fallback_enabled = {cfg.llm_fallback_enabled}\n"
            f"  阻断置信度阈值 llm_block_confidence = {cfg.llm_block_confidence}\n"
            f"  词边界 keyword_word_boundary = {cfg.keyword_word_boundary}\n"
            f"  判定缓存 = {cache_text}\n"
            f"  会话历史 n = {cfg.recent_chat_n}\n"
            f"  群聊上下文 m = {cfg.recent_group_m}\n"
            f"  审查 provider = {cfg.llm_provider_id or '(回退会话当前 provider)'}\n"
            f"  近 24h 违规数 = {recent_24h}\n"
            f"  关键词数 = {kw_count}\n"
            f"{stats_text}"
        )
        yield event.plain_result(text)

    @llm_guard.command("on")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def cmd_on(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """开启审查（enabled=true）。"""
        ok = self._set_config("enabled", True)
        yield event.plain_result(
            "LLM Guard 审查已开启" if ok else "LLM Guard 配置保存失败"
        )

    @llm_guard.command("off")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def cmd_off(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """关闭审查（enabled=false）。"""
        ok = self._set_config("enabled", False)
        yield event.plain_result(
            "LLM Guard 审查已关闭" if ok else "LLM Guard 配置保存失败"
        )

    @llm_guard.command("judge")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def cmd_judge(
        self, event: AstrMessageEvent, action: str = ""
    ) -> AsyncGenerator[MessageEventResult, None]:
        """切换关键词命中后 LLM 复核开关：``/llm_guard judge on|off``。"""
        action = (action or "").strip().lower()
        if action == "on":
            ok = self._set_config("llm_judge_enabled", True)
            msg = "关键词命中后 LLM 复核已开启" if ok else "LLM Guard 配置保存失败"
        elif action == "off":
            ok = self._set_config("llm_judge_enabled", False)
            msg = "关键词命中后 LLM 复核已关闭" if ok else "LLM Guard 配置保存失败"
        else:
            msg = "用法：/llm_guard judge on|off"
        yield event.plain_result(msg)

    @llm_guard.command("kw")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def cmd_kw(
        self,
        event: AstrMessageEvent,
        sub: str = "",
        word: str = "",
    ) -> AsyncGenerator[MessageEventResult, None]:
        """关键词管理：``kw list|add|del``。

        - ``/llm_guard kw list`` — 列出关键词（前 20 条，标注 [正则]）；
        - ``/llm_guard kw add <word>`` — 添加；``/.../`` 视为正则；
        - ``/llm_guard kw del <word>`` — 删除。
        """
        sub = (sub or "").strip().lower()
        if sub == "list":
            yield event.plain_result(await self._format_keyword_list())
            return
        if sub == "add":
            if not word:
                yield event.plain_result("用法：/llm_guard kw add <word>")
                return
            yield event.plain_result(await self._add_keyword(word))
            return
        if sub == "del":
            if not word:
                yield event.plain_result("用法：/llm_guard kw del <word>")
                return
            yield event.plain_result(await self._del_keyword(word))
            return
        yield event.plain_result("用法：/llm_guard kw list|add <word>|del <word>")

    @llm_guard.command("reload")
    @filter.permission_type(filter.PermissionType.ADMIN)
    async def cmd_reload(
        self, event: AstrMessageEvent
    ) -> AsyncGenerator[MessageEventResult, None]:
        """从 storage 重新加载关键词到匹配器缓存。"""
        try:
            cfg = Config.from_config(self.config)
            self.matcher.reload(
                await self._load_keywords(),
                word_boundary=cfg.keyword_word_boundary,
            )
            yield event.plain_result(
                f"关键词缓存已重载，当前 {self.matcher.keywords_count()} 条"
            )
        except Exception as e:  # noqa: BLE001 - 重载失败提示用户但不崩
            logger.warning(f"llm_guard 重载关键词失败: {e}")
            yield event.plain_result(f"关键词重载失败: {e}")

    # ------------------------------------------------------------------
    # 记录构造辅助
    # ------------------------------------------------------------------
    def _build_record(
        self,
        event,
        result,
        *,
        reason_type: str,
        status: str,
        note: str,
    ) -> dict[str, Any]:
        """构造违规记录字典，消除放行/阻断两处 record 构造的重复。

        Args:
            event: 消息事件。
            result: 审查结果。
            reason_type: 原因类型。
            status: 记录状态。
            note: 备注。

        Returns:
            可直接传给 ``storage.add_violation`` 的字段字典。
        """
        return {
            "created_at": now_ms(),
            "platform": event.get_platform_name() or "",
            "unified_msg_origin": event.unified_msg_origin or "",
            "session_id": event.session_id or "",
            "group_id": event.get_group_id() or "",
            "sender_id": event.get_sender_id() or "",
            "sender_name": event.get_sender_name() or "",
            "raw_text": result.raw_text or getattr(event, "message_str", "") or "",
            "reason_type": reason_type,
            "matched_keyword": result.matched_keyword or "",
            "llm_reason": result.llm_reason or "",
            "status": status,
            "note": note,
        }

    # ------------------------------------------------------------------
    # 指令辅助方法
    # ------------------------------------------------------------------
    def _set_config(self, key: str, value) -> bool:
        """写入一项配置并持久化。

        Args:
            key: 配置键名（须与 _conf_schema.json 一致）。
            value: 配置值。

        Returns:
            持久化成功返回 True；若 config 不支持 save_config 则仅内存生效并返回 False。
        """
        try:
            self.config[key] = value
            save = getattr(self.config, "save_config", None)
            if callable(save):
                save()
                return True
            # 非 AstrBotConfig（如纯 dict 兜底）：仅内存生效。
            logger.warning(
                f"llm_guard: config 无 save_config，仅内存生效: {key}={value}"
            )
            return False
        except Exception as e:  # noqa: BLE001 - 配置写入失败不应抛
            logger.warning(f"llm_guard 保存配置失败 ({key}={value}): {e}")
            return False

    async def _load_keywords(self) -> list[tuple[str, bool]]:
        """从 storage 加载全部关键词，构造匹配器所需 ``[(word, is_regex), ...]``。

        Returns:
            关键词列表；storage 为空或异常时返回空列表。
        """
        if self.storage is None:
            return []
        try:
            rows = await self.storage.list_keywords()
            # rows: [(id, keyword, is_regex), ...]
            return [(word, bool(is_regex)) for _, word, is_regex in rows]
        except Exception as e:  # noqa: BLE001 - 加载失败降级为空
            logger.warning(f"llm_guard 加载关键词失败: {e}")
            return []

    async def _format_keyword_list(self) -> str:
        """格式化关键词列表（前 20 条，标注 [正则]）为回复文本。"""
        try:
            rows = await self.storage.list_keywords()
        except Exception as e:  # noqa: BLE001 - 读取失败友好提示
            logger.warning(f"llm_guard 读取关键词失败: {e}")
            return f"读取关键词失败: {e}"
        if not rows:
            return "当前没有关键词。"
        lines = [f"关键词列表（共 {len(rows)} 条，显示前 20 条）："]
        for idx, (_kid, word, is_regex) in enumerate(rows[:20], start=1):
            tag = " [正则]" if is_regex else ""
            lines.append(f"{idx}. {word}{tag}")
        if len(rows) > 20:
            lines.append(f"...（还有 {len(rows) - 20} 条未显示）")
        return "\n".join(lines)

    async def _add_keyword(self, raw: str) -> str:
        """解析并添加关键词，成功后重载匹配器。"""
        word, is_regex = parse_keyword_input(raw)
        try:
            success = await self.storage.add_keyword(word, is_regex)
        except Exception as e:  # noqa: BLE001 - DB 异常友好提示
            logger.warning(f"llm_guard 添加关键词失败: {e}")
            return f"添加关键词失败: {e}"
        if not success:
            return f"关键词已存在，未重复添加：{word}"
        # 写入成功，重载匹配器缓存使其即时生效（穿入当前词边界策略）。
        cfg = Config.from_config(self.config)
        self.matcher.reload(
            await self._load_keywords(), word_boundary=cfg.keyword_word_boundary
        )
        tag = "（正则）" if is_regex else ""
        return f"已添加关键词{tag}：{word}（当前共 {self.matcher.keywords_count()} 条）"

    async def _del_keyword(self, raw: str) -> str:
        """删除关键词，成功后重载匹配器。

        为与 :meth:`_add_keyword` 对称，对输入同样走 :func:`parse_keyword_input`
        归一化（``/.../`` 形式会剥壳），确保用添加时的同一字符串删除即可命中。
        """
        word, _is_regex = parse_keyword_input(raw)
        try:
            removed = await self.storage.remove_keyword(word)
        except Exception as e:  # noqa: BLE001 - DB 异常友好提示
            logger.warning(f"llm_guard 删除关键词失败: {e}")
            return f"删除关键词失败: {e}"
        if not removed:
            return f"未找到该关键词：{word}"
        # 删除成功，重载匹配器缓存（穿入当前词边界策略）。
        cfg = Config.from_config(self.config)
        self.matcher.reload(
            await self._load_keywords(), word_boundary=cfg.keyword_word_boundary
        )
        return f"已删除关键词：{word}（当前共 {self.matcher.keywords_count()} 条）"

    # ------------------------------------------------------------------
    # 卸载
    # ------------------------------------------------------------------
    async def terminate(self) -> None:
        """插件卸载：关闭存储、记日志。

        短连接模式下 close 为空操作，但保留调用以兼容未来连接池实现。
        """
        try:
            if self.storage:
                self.storage.close()
        except Exception:  # noqa: BLE001 - 卸载阶段吞掉一切异常
            pass
        logger.info("astrbot_plugin_llm_guard 已卸载")

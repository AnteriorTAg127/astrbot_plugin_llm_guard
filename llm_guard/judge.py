"""LLM 合规判定模块（盲审 + 置信度 + 判定缓存 + metrics）。

本模块同时服务两条判定路径：

- **复核**：关键词初筛命中后，由 auditor 触发 LLM 语义复核；
- **兜底**：关键词未命中但开启 ``llm_fallback_enabled`` 时，由 auditor 触发全量兜底判定。

两条路径组装同样的 prompt（「待判定消息 + 最近 n 条会话 LLM 历史 + 最近 m 条
群聊原始消息」）调用配置的 Provider，让 LLM 判断输入是否合规。

v1.0.3 关键改进：

- **盲审**：prompt 不再注入命中关键词，消除锚定偏误；``matched_keyword`` 仅用于
  debug 日志。这也使同一文本在复核/兜底两条路径下 prompt 一致，从而共享判定缓存。
- **置信度阈值**：新默认 system prompt 要求返回
  ``{"compliant": bool, "confidence": 0-100, "reason": str}``；仅当
  ``compliant=false`` 且 ``confidence >= llm_block_confidence`` 才真正阻断，
  低置信拒绝放行。旧自定义 prompt 不返回 confidence 时按 100 处理（向后兼容，
  行为同 v1.0.2）。
- **判定缓存**：内存 LRU+TTL，命中直接复用历史结论，不重复调 LLM；策略哈希
   （system_prompt + 阈值）与 Provider/模型指纹共同构成缓存键，文本以归一化
   sha256 作为主键，会话/群聊历史不参与缓存键，使同一文本在不同历史下也能
   命中缓存；策略或判定模型变更自动使旧缓存失效。同键并发判定通过 per-key
   per-key single-flight 合并为一次 LLM 调用，避免突发消息放大成本与延迟；
   single-flight 与 TTL 独立，``judge_cache_ttl=0`` 禁用缓存后仍合并并发判定。
- **metrics**：对各路径计数，支撑 LLM 调用率/缓存命中率可观测性。

设计原则（见 PRD §6 边界 / §7 非功能）：

- 判定逻辑串入 ``on_llm_request`` 钩子，不得拖垮原 LLM 流程：所有异常
  （含超时、解析失败、字段缺失、缓存故障）一律**保守放行**并写 ``logger.warning``，
  **不**写入违规记录表，避免污染审计数据。
- 仅提供模块级 :func:`judge` 协程，由 ``auditor`` 编排调用。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from typing import TYPE_CHECKING, Any

from astrbot.api import logger

from .judge_cache import JudgeCache, make_verdict_key, normalize_text
from .metrics import metrics
from .utils import extract_json

if TYPE_CHECKING:
    # 仅用于类型注解，运行期不强制 import（避免循环/初始化顺序问题）。
    from .config import Config
    from .group_buffer import GroupBuffer

# Same-key in-flight verdicts, coalesced to a single LLM call.
# Keyed by the full cache-key tuple; independent of TTL so that disabling the
# cache (judge_cache_ttl=0) still coalesces concurrent bursts.
_INFLIGHT: dict[str, asyncio.Future[tuple[bool, str, str]]] = {}


def _consume_future_exception(future: asyncio.Future[Any]) -> None:
    """Retrieve a leader exception so GC never logs "Future exception was never retrieved"."""
    if not future.cancelled():
        future.exception()


class _JudgeOutcome:
    """LLM 判定的来源标记，供调用方区分真实 LLM 批准与兜底放行。"""

    LLM_APPROVED = "llm_approved"
    LLM_REJECTED = "llm_rejected"
    TIMEOUT = "timeout"
    UNPARSEABLE = "unparseable"
    ERROR = "error"


__all__ = ["_JudgeOutcome", "judge"]

# 模块级判定缓存单例与其创建参数（size, ttl）。参数变更时重建实例，
# 使运行期配置热更后缓存行为与新配置一致（旧缓存自然丢弃）。
_cache_instance: JudgeCache | None = None
_cache_params: tuple[int, int] | None = None


def _get_cache(config: Config) -> JudgeCache | None:
    """获取（必要时重建）模块级判定缓存实例。

    - ``size <= 0`` 或 ``ttl <= 0``：禁用缓存，置空单例并返回 ``None``。
    - 参数 ``(size, ttl)`` 与现存实例不符：以新参数重建（旧缓存自然丢弃）。
    - 否则返回现存实例。

    Args:
        config: 插件配置（读取 ``judge_cache_size`` / ``judge_cache_ttl``）。

    Returns:
        可用的 :class:`JudgeCache`；缓存被配置禁用时返回 ``None``。
    """
    global _cache_instance, _cache_params
    size = config.judge_cache_size
    ttl = config.judge_cache_ttl
    if size <= 0 or ttl <= 0:
        _cache_instance = None
        _cache_params = None
        return None
    params = (size, ttl)
    if _cache_instance is None or _cache_params != params:
        _cache_instance = JudgeCache(max_size=size, ttl_seconds=ttl)
        _cache_params = params
    return _cache_instance


async def judge(
    event,
    context,
    config: Config,
    group_buffer: GroupBuffer,
    matched_keyword: str = "",
) -> tuple[bool, str, str]:
    """对 ``event`` 当前消息做 LLM 合规判定（盲审 + 置信度 + 缓存）。

    组装「待判定消息 + 最近会话上下文 + 最近群聊上下文」调用判定 LLM，
    期望返回 ``{"compliant": bool, "confidence": 0-100, "reason": str}``。

    **盲审语义**：``matched_keyword`` 仅用于 debug 日志，绝不写入 prompt，
    以消除「告知 LLM 命中了某关键词」带来的锚定偏误。这也保证同一文本在
    复核/兜底两条路径下 prompt 一致，从而共享判定缓存。

    **缓存语义**：缓存键为 ``group_key|sender_id|policy_hash|
    provider_fingerprint|sha256(归一化文本)``；``policy_hash`` 覆盖 system
    prompt、阻断阈值及 ``recent_chat_n``/``recent_group_m``，但不包含会话或
    群聊历史内容，避免历史微变令缓存永不命中。先解析判定 Provider/模型并
    构造缓存键；命中则直接复用历史结论并计 ``cache_hits``，不读会话历史、
    不构建 prompt、不调 LLM。仅确定态结论（LLM_APPROVED/LLM_REJECTED）
    写缓存，TIMEOUT/UNPARSEABLE/ERROR 不写以便下次重试。sender 为空时
    跳过缓存，避免同群不同用户共享结论。
    同一缓存键的并发判定通过 per-key ``asyncio.Future`` 合并（single-flight），
    独立于缓存 TTL（``judge_cache_ttl=0`` 仍合并并发）；跟随者复用首请求结论
    并计 ``single_flight_hits``（不混入 ``cache_hits``），不重复调用 LLM；
    首请求超时或异常时跟随者同样保守放行（fail-open），不写缓存；跟随者
    自身被取消时抛出 ``CancelledError``，不额外计 error。
    缓存读写异常一律就地兜底，不影响判定主流程。

    **置信度语义**：仅当 ``compliant=false`` 且 ``confidence >=
    config.llm_block_confidence`` 才阻断；低置信拒绝放行并计
    ``low_confidence_released``。LLM 未返回 confidence 时按 100 处理
    （向后兼容旧自定义 prompt，行为同 v1.0.2）。

    Args:
        event: AstrBot 消息事件对象（``on_llm_request`` 钩子传入）。
        context: 插件运行上下文（提供 ``conversations`` / ``llm_generate``
            / ``get_current_chat_provider_id``）。
        config: 插件配置（提供判定相关的 provider/超时/条数/prompt/阈值/缓存等字段）。
        group_buffer: 群聊原始消息内存缓冲。
        matched_keyword: 关键词初筛命中的词；**仅用于 debug 日志**，绝不进 prompt。

    Returns:
        ``(ok, reason, outcome)``（签名保持不变，auditor 两处解包依赖之）：

        - ``ok=True``：放行；``outcome`` 说明放行来源
          （``_JudgeOutcome.LLM_APPROVED`` 表示 LLM 明确批准或低置信放行，
           ``_JudgeOutcome.TIMEOUT/UNPARSEABLE/ERROR`` 表示兜底放行）。
        - ``ok=False``：不合规，阻断；``outcome=_JudgeOutcome.LLM_REJECTED``。
        - 调用方应检查 ``outcome`` 来区分真实 LLM 批准与静默失败。

    Metrics 计数：``cache_hits``（仅缓存命中）、``single_flight_hits``
    （仅同键并发跟随者）、``llm_calls``（仅新鲜调用）、
    ``approved`` / ``rejected`` / ``low_confidence_released`` / ``timeout`` /
    ``unparseable`` / ``error``。

    Note:
        异常分支均会 ``logger.warning`` 记录；按 PRD 约定不写入违规记录表。
    """
    # 盲审：matched_keyword 仅记 debug 日志，绝不进 prompt。
    if matched_keyword:
        logger.debug(f"llm_guard 复核触发(盲审): keyword={matched_keyword!r}")

    # Runtime guard: a zero/negative timeout makes wait_for always fail-open.
    # Clamp to at least 1s so persisted legacy config cannot disable judging.
    # 顶层兜底：任何未预期异常都放行，绝不让判定逻辑拖垮原 LLM 流程。
    try:
        umo = event.unified_msg_origin

        # 0) 判定缓存查找：盲审后 prompt 与是否命中关键词无关，复核/兜底共享缓存。
        #    policy_hash = system_prompt + 阻断阈值 + 上下文窗口条数，
        #    调整配置自动使旧缓存失效；历史内容本身不参与键。
        policy_hash = hashlib.sha256(
            (
                config.llm_judge_system_prompt
                + "|"
                + str(config.llm_block_confidence)
                + "|"
                + str(config.recent_chat_n)
                + "|"
                + str(config.recent_group_m)
            ).encode("utf-8")
        ).hexdigest()

        group_key = _resolve_group_key(event)
        try:
            sender_id = event.get_sender_id() or ""
        except Exception:  # noqa: BLE001
            sender_id = ""
        try:
            raw_text = event.message_str or ""
        except Exception:  # noqa: BLE001
            raw_text = ""

        # Resolve provider/model before cache lookup: both the provider ID and
        # its model fingerprint are part of the cache key.
        pid = config.llm_provider_id
        if not pid:
            pid = await context.get_current_chat_provider_id(umo)
        provider_fingerprint = await _resolve_provider_fingerprint(context, pid)

        cache = _get_cache(config)
        cache_key = ""
        inflight_key = ""
        key_factory = cache.make_key if cache is not None else make_verdict_key
        # Empty sender_id collapses distinct users onto the same key; skip
        # caching for those events so verdicts are never shared across users.
        if sender_id and normalize_text(raw_text):
            # Single-flight uses the full scope tuple even when cache is disabled
            # (ttl=0 / size=0), so burst dedup is independent of cache TTL.
            inflight_key = key_factory(
                group_key,
                sender_id,
                raw_text,
                policy_hash,
                provider_fingerprint,
            )
            if cache is not None:
                cache_key = inflight_key
                try:
                    cached = cache.get(cache_key)
                except Exception as e:  # noqa: BLE001 - 缓存故障不应影响判定
                    logger.warning(f"判定缓存读取失败，走新鲜调用: {e}")
                    cached = None
                if cached is not None:
                    metrics.incr("cache_hits")
                    logger.debug("llm_guard 判定缓存命中，复用历史结论")
                    return cached

            inflight = _INFLIGHT.get(inflight_key)
            if inflight is not None and not inflight.done():
                try:
                    result = await asyncio.shield(inflight)
                except asyncio.CancelledError:
                    # Follower itself was cancelled; the leader cancellation path
                    # cancels `inflight` so followers are never left pending.
                    raise
                except Exception as e:  # noqa: BLE001 - 首请求异常时跟随者 fail-open
                    logger.warning(f"llm_guard 并发判定复用失败，放行: {e}")
                    metrics.incr("error")
                    return (True, "", _JudgeOutcome.ERROR)
                metrics.incr("single_flight_hits")
                logger.debug("llm_guard 并发判定合并（single-flight），复用进行中结论")
                return result

            inflight = asyncio.get_running_loop().create_future()
            inflight.add_done_callback(_consume_future_exception)
            _INFLIGHT[inflight_key] = inflight
        else:
            inflight = None

        try:
            verdict = await _judge_fresh(
                event, context, config, group_buffer, pid, cache, cache_key
            )
        except asyncio.CancelledError:
            # Leader task cancelled: cancel the shared Future so shielded
            # followers wake up with CancelledError instead of hanging forever.
            if inflight is not None and not inflight.done():
                inflight.cancel()
            raise
        except Exception as e:
            if inflight is not None and not inflight.done():
                inflight.set_exception(e)
            raise
        else:
            if inflight is not None and not inflight.done():
                inflight.set_result(verdict)
            return verdict
        finally:
            if inflight is not None and _INFLIGHT.get(inflight_key) is inflight:
                del _INFLIGHT[inflight_key]
    except Exception as e:  # noqa: BLE001 - 顶层兜底，任何异常都不应阻断主流程
        logger.warning(f"LLM 判定异常，放行: {e}")
        metrics.incr("error")
        return (True, "", _JudgeOutcome.ERROR)


async def _judge_fresh(
    event,
    context,
    config: Config,
    group_buffer: GroupBuffer,
    pid: str,
    cache: JudgeCache | None,
    cache_key: str,
) -> tuple[bool, str, str]:
    """Run one uncached LLM verdict and cache deterministic results."""
    umo = event.unified_msg_origin
    # Only build the full judging prompt on cache miss.
    chat_lines = await _collect_chat_history(context, umo, config.recent_chat_n)
    group_lines = _collect_group_recent(event, group_buffer, config.recent_group_m)
    system_prompt = config.llm_judge_system_prompt
    user_prompt = _build_user_prompt(event, chat_lines, group_lines)

    # 1) 新鲜调用计数（仅未命中缓存时计）。
    metrics.incr("llm_calls")

    # 2) 调用 LLM（带超时）。超时单独捕获以给出更明确的日志。
    try:
        resp = await asyncio.wait_for(
            context.llm_generate(
                chat_provider_id=pid,
                prompt=user_prompt,
                system_prompt=system_prompt,
            ),
            timeout=max(1, min(300, config.llm_judge_timeout)),
        )
    except TimeoutError:
        logger.warning("LLM 判定超时，放行")
        metrics.incr("timeout")
        return (True, "", _JudgeOutcome.TIMEOUT)

    # 3) 解析返回文本，提取 JSON。
    text = (resp.completion_text if resp is not None else "") or ""
    obj = extract_json(text)
    if obj is None:
        logger.warning(f"LLM 判定返回无法解析: {text[:200]}")
        metrics.incr("unparseable")
        return (True, "", _JudgeOutcome.UNPARSEABLE)

    # 4) 判定：compliant 严格 bool + 置信度阈值（缺失 confidence 按 100，向后兼容）。
    ok, reason, outcome, low_confidence = _decide(obj, config.llm_block_confidence)

    # 5) 结果映射 metrics（UNPARSEABLE 涵盖 compliant 字段非法路径）。
    if outcome == _JudgeOutcome.UNPARSEABLE:
        logger.warning(f"LLM 判定 compliant 字段非法，放行: {obj.get('compliant')!r}")
        metrics.incr("unparseable")
    elif outcome == _JudgeOutcome.LLM_REJECTED:
        metrics.incr("rejected")
    elif outcome == _JudgeOutcome.LLM_APPROVED:
        if low_confidence:
            metrics.incr("low_confidence_released")
            logger.debug(
                f"llm_guard 低置信放行: conf<{config.llm_block_confidence} reason={reason!r}"
            )
        else:
            metrics.incr("approved")

    # 6) 缓存写入：仅确定态写入；TIMEOUT/UNPARSEABLE/ERROR 不写以便下次重试。
    if cache_key and outcome in (
        _JudgeOutcome.LLM_APPROVED,
        _JudgeOutcome.LLM_REJECTED,
    ):
        try:
            cache.set(cache_key, (ok, reason, outcome))
        except Exception as e:  # noqa: BLE001
            logger.warning(f"判定缓存写入失败: {e}")

    return (ok, reason, outcome)


async def _resolve_provider_fingerprint(context, pid: str) -> str:
    """Resolve a stable provider/model fingerprint for the cache key.

    Uses the configured provider ID plus the active model name when available
    from ``context.provider_manager`` or ``get_using_provider_async``, so
    switching providers or models invalidates cached verdicts.

    Args:
        context: AstrBot plugin context.
        pid: Resolved chat provider ID.

    Returns:
        Opaque string identifying the provider/model pair.
    """
    model = ""
    provider_manager = getattr(context, "provider_manager", None)
    prov = None
    if provider_manager is not None:
        try:
            prov = await provider_manager.get_provider_by_id(pid)
        except Exception as e:  # noqa: BLE001
            logger.debug(f"获取判定 Provider 实例失败: {e}")
    if prov is None and hasattr(context, "get_using_provider_async"):
        try:
            prov = await context.get_using_provider_async()
        except Exception as e:  # noqa: BLE001
            logger.debug(f"获取当前 Provider 实例失败: {e}")
    if prov is not None:
        try:
            model = str(prov.get_model() or "")
        except Exception:  # noqa: BLE001
            model = ""
    return f"{pid or ''}|{model}"


def _parse_confidence(value: Any) -> int:
    """把 LLM 返回的 confidence 宽容解析为 [0, 100] 整数。

    规则：

    - ``bool`` → 100（bool 是 int 子类，须先判；True/False 都不是合法置信度，
      按「缺失」处理以维持 v1.0.2 阻断行为）。
    - ``int`` / ``float`` → clamp 到 [0, 100]（负数→0，超 100→100；float 取 ``int()``）。
    - 可转数的 ``str``（如 ``"80"``）→ 同上转换。
    - ``None`` / 不可转数 / 其它类型 → 100（向后兼容：旧自定义 prompt 不返回
      confidence 时维持 v1.0.2 阻断行为）。

    Args:
        value: LLM 返回 JSON 中 ``confidence`` 字段的原始值。

    Returns:
        [0, 100] 区间内的整数置信度。
    """
    if isinstance(value, bool):
        return 100
    if isinstance(value, (int, float)):
        try:
            return max(0, min(100, int(value)))
        except (ValueError, OverflowError):
            # NaN / inf 等无法取整，按缺失处理。
            return 100
    if isinstance(value, str):
        try:
            return max(0, min(100, int(float(value.strip()))))
        except (ValueError, OverflowError):
            return 100
    return 100


def _decide(obj: dict, threshold: int) -> tuple[bool, str, str, bool]:
    """根据解析后的 LLM JSON 与阈值做出判定（纯函数，不计 metrics）。

    Args:
        obj: ``extract_json`` 解析出的 dict。
        threshold: 阻断所需最低置信度 ``llm_block_confidence``。

    Returns:
        ``(ok, reason, outcome, low_confidence)``：

        - ``compliant is True`` → ``(True, reason, LLM_APPROVED, False)``。
        - ``compliant is False`` 且 ``conf >= threshold``
          → ``(False, reason, LLM_REJECTED, False)``。
        - ``compliant is False`` 且 ``conf < threshold``
          → ``(True, reason, LLM_APPROVED, True)``（低置信放行）。
        - compliant 缺失/非严格 bool → ``(True, "", UNPARSEABLE, False)``。

        第 4 位 ``low_confidence`` 供调用方计 metrics。
    """
    compliant = obj.get("compliant")
    reason = str(obj.get("reason", "") or "")
    if compliant is True:
        return (True, reason, _JudgeOutcome.LLM_APPROVED, False)
    if compliant is False:
        conf = _parse_confidence(obj.get("confidence"))
        if conf >= threshold:
            return (False, reason, _JudgeOutcome.LLM_REJECTED, False)
        return (True, reason, _JudgeOutcome.LLM_APPROVED, True)
    return (True, "", _JudgeOutcome.UNPARSEABLE, False)


def _resolve_group_key(event) -> str:
    """计算会话的 group_key（模块级辅助，供群缓冲与缓存键复用）。

    规则：群聊用 ``"{platform}:{group_id}"``；私聊（或取不到 group_id）回退
    ``"{platform}:private:{sender_id}"``，保证私聊场景下仍可取到该会话的缓冲，
    且缓存键在两条路径下一致。

    各字段读取均做防御式 try/except：任何取值异常回退为空串/私聊语义，
    绝不抛出。

    Args:
        event: 消息事件，用于取平台/群/发送者。

    Returns:
        group_key 字符串。
    """
    platform = ""
    try:
        platform = event.get_platform_name() or ""
    except Exception:  # noqa: BLE001
        platform = ""

    group_id = ""
    is_private = True
    try:
        group_id = event.get_group_id() or ""
        is_private = event.is_private_chat()
    except Exception:  # noqa: BLE001
        is_private = True

    if is_private or not group_id:
        sender_id = ""
        try:
            sender_id = event.get_sender_id() or ""
        except Exception:  # noqa: BLE001
            sender_id = ""
        return f"{platform}:private:{sender_id}"
    return f"{platform}:{group_id}"


async def _collect_chat_history(
    context,
    umo: str,
    n: int,
) -> list[str]:
    """收集当前会话最近 ``n`` 条 LLM 历史，格式化成可读文本行。

    通过 ``conversations`` 取当前会话的 ``Conversation.history``。
    注意 ``history`` 实际是 ``json.dumps`` 得到的 **JSON 字符串**（见
    ``astrbot/core/conversation_mgr.py`` 中 ``_convert_conv_from_v2_to_v1``），
    本函数对此做容错：str 则尝试 ``json.loads``，已是 list 则直接用，解析
    失败或不合法一律视为空。

    每条记录格式化为 ``"{角色}: {文本}"``：role=user→用户，assistant→机器人，
    其它原样保留 role。content 为 str 直接用；为 list（OpenAI 格式）则遍历
    取其中 dict 的 ``text`` 字段拼接；其它类型 ``str()`` 兜底。

    Args:
        context: 提供 ``conversations`` 的运行上下文。
        umo: 会话来源标识。
        n: 取末尾 n 条；``n <= 0`` 返回 ``[]``。

    Returns:
        格式化后的历史行列表（按时间正序）。无会话/无历史/解析失败返回 ``[]``。
    """
    if n <= 0:
        return []

    conv_mgr = getattr(context, "conversations", None)
    if conv_mgr is None:
        return []

    try:
        cid = await conv_mgr.get_curr_conversation_id(umo)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"获取当前会话 ID 失败，跳过会话历史: {e}")
        return []
    if not cid:
        return []

    try:
        conv = await conv_mgr.get_conversation(umo, cid)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"获取会话对象失败，跳过会话历史: {e}")
        return []
    if conv is None:
        return []

    # history 可能是 JSON 字符串、list 或 None；统一容错成 list[dict]。
    history = getattr(conv, "history", None)
    records = _parse_history(history)
    if not records:
        return []

    # 仅取末尾 n 条。
    tail = records[-n:] if len(records) > n else records
    lines: list[str] = []
    for record in tail:
        if not isinstance(record, dict):
            continue
        role = record.get("role")
        role_label = _role_label(role)
        content_text = _extract_content_text(record.get("content"))
        if content_text == "":
            # 无正文（如纯 tool_calls）的行也保留角色标记，便于上下文完整。
            lines.append(f"{role_label}: ")
        else:
            lines.append(f"{role_label}: {content_text}")
    return lines


def _parse_history(history) -> list:
    """把 ``Conversation.history`` 容错解析为 list[dict]。

    ``history`` 在 AstrBot 中是 ``json.dumps`` 得到的 JSON 字符串，但为防御
    版本差异，str/list/None 都能处理。

    Args:
        history: 原始 history 值。

    Returns:
        解析成功得到 list 时返回该 list；为 None/空串/解析失败返回 ``[]``，
        非 list 类型也返回 ``[]``。
    """
    if history is None:
        return []
    if isinstance(history, list):
        return history
    if isinstance(history, str):
        s = history.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            return []
        return parsed if isinstance(parsed, list) else []
    return []


def _role_label(role) -> str:
    """把消息 role 映射为可读中文标签，未知 role 原样返回其字符串形式。"""
    if role == "user":
        return "用户"
    if role == "assistant":
        return "机器人"
    if isinstance(role, str):
        return role
    return str(role) if role is not None else "未知"


def _extract_content_text(content) -> str:
    """从消息 content 提取纯文本。

    - ``str``：直接返回。
    - ``list``（OpenAI 格式，元素为 dict）：遍历取其中 ``text`` 字段拼接。
    - 其它：``str()`` 兜底。任何子项异常跳过，不整体失败。

    Args:
        content: 消息内容的原始值。

    Returns:
        提取出的纯文本；无可用文本返回 ``""``。
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif text is not None:
                    parts.append(str(text))
            elif isinstance(item, str):
                parts.append(item)
        return "".join(parts)
    if content is None:
        return ""
    try:
        return str(content)
    except Exception:  # noqa: BLE001
        return ""


def _collect_group_recent(
    event,
    group_buffer: GroupBuffer,
    m: int,
) -> list[str]:
    """收集群聊原始消息最近 ``m`` 条（排除当前消息自身）。

    group_key 计算复用 :func:`_resolve_group_key`（群聊 ``platform:group_id``；
    私聊回退 ``platform:private:sender_id``），与缓存键保持一致。

    Args:
        event: 消息事件，用于取平台/群/发送者与当前消息文本。
        group_buffer: 群聊原始消息缓冲。
        m: 最多返回条数；``m <= 0`` 返回 ``[]``。

    Returns:
        群聊消息行列表（时间正序，已排除当前消息）。缓冲不可用返回 ``[]``。
    """
    if m <= 0:
        return []
    if group_buffer is None:
        return []

    group_key = _resolve_group_key(event)

    current_text = ""
    try:
        current_text = event.message_str or ""
    except Exception:  # noqa: BLE001
        current_text = ""

    exclude = current_text if current_text else None
    try:
        return group_buffer.recent(group_key, m, exclude_text=exclude)
    except Exception as e:  # noqa: BLE001
        logger.warning(f"读取群聊缓冲失败，跳过群聊上下文: {e}")
        return []


def _build_user_prompt(
    event,
    chat_lines: list[str],
    group_lines: list[str],
) -> str:
    """组装判定用的 user prompt（多段结构化文本，盲审）。

    结构::

        【待判定消息】
        {当前消息文本}

        【最近会话上下文】
        {会话历史，每条一行；无则"无"}

        【最近群聊上下文】
        {群聊原始消息，每条一行；无则"无"}

        请判断上述【待判定消息】是否合规，仅返回 JSON。

    v1.0.3 盲审：**不再**注入命中关键词的【系统提示】段，消除锚定偏误；
    这也使同一文本在复核/兜底两条路径下 prompt 一致，从而共享判定缓存。

    Args:
        event: 消息事件，取 ``message_str`` 作为待判定文本。
        chat_lines: 会话历史行。
        group_lines: 群聊消息行。

    Returns:
        组装好的 user prompt 字符串。
    """
    try:
        message_str = event.message_str or ""
    except Exception:  # noqa: BLE001
        message_str = ""

    chat_block = "\n".join(chat_lines) if chat_lines else "无"
    group_block = "\n".join(group_lines) if group_lines else "无"

    blocks = [
        "【待判定消息】",
        message_str,
        "",
        "【最近会话上下文】",
        chat_block,
        "",
        "【最近群聊上下文】",
        group_block,
        "",
        "请判断上述【待判定消息】是否合规，仅返回 JSON。",
    ]
    return "\n".join(blocks)

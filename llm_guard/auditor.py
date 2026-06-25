"""审查编排模块。

提供 :func:`audit`：在消息进入 LLM 调用前依次执行
"前置豁免 → 关键词初筛 → LLM 兜底判定" 三道审查，命中任一即返回阻断结果，
交由 main 钩子执行 ``stop_event`` / 提示 / 写记录。

设计要点：
- **绝不抛出**：整函数包顶层 try/except，任何异常放行并记日志，保证原 LLM 流程不崩。
- **不直接调 LLM**：LLM 判定复用 :mod:`llm_guard.judge` 的 :func:`judge`，
  本模块只做编排与结果包装。
- **不写群缓冲**：群聊原始消息缓冲由 main 的监听器在 audit 之前写入，本函数只读取。
"""

from __future__ import annotations

from dataclasses import dataclass

from astrbot.api import logger

from .config import Config
from .group_buffer import GroupBuffer
from .judge import _JudgeOutcome, judge
from .matcher import KeywordMatcher

__all__ = ["AuditResult", "audit"]


@dataclass
class AuditResult:
    """单次审查的结果。

    三种终态：
    - 放行（正常通过）：``blocked=False, skipped=False``
    - 跳过（前置豁免 / 插件未启用）：``skipped=True``（隐含不阻断）
    - 阻断：``blocked=True``，并按 ``reason_type`` 填充命中词或 LLM 理由

    Attributes:
        blocked: 是否阻断（True 表示命中规则需拦截）。
        skipped: 是否被前置豁免或插件关闭（True 表示根本没进入审查）。
        reason_type: 阻断原因类型，``"keyword"`` / ``"llm"`` / ``""``。
        matched_keyword: 关键词命中时填命中词原样，否则空串。
        llm_reason: LLM 判定不合规时填理由，否则空串。
        raw_text: 被审查的原始消息纯文本，便于 main 写违规记录。
        keyword_cleared_by_llm: 关键词命中但 LLM 复核通过，标记为放行
            （main 据此写一条 "LLM复核放行" 记录）。
    """

    blocked: bool = False
    skipped: bool = False
    reason_type: str = ""
    matched_keyword: str = ""
    llm_reason: str = ""
    raw_text: str = ""
    keyword_cleared_by_llm: bool = False


async def audit(  # noqa: PLR0913 - 参数为编排所需依赖，集中注入便于测试与解耦
    event,
    context,
    config: Config,
    storage,
    matcher: KeywordMatcher,
    group_buffer: GroupBuffer,
) -> AuditResult:
    """对一条消息执行审查编排。

    审查链路（见 PRD §2.1 / §2.3）：
    1. 前置豁免：插件未启用 / 仅群聊且为私聊 / 管理员豁免 / 白名单用户 → 跳过放行。
    2. 关键词初筛：命中 → 阻断（reason_type=keyword）。
    3. LLM 兜底判定：不合规 → 阻断（reason_type=llm）；judge 内部已消化异常并放行。
    4. 否则放行。

    任何环节异常：放行（skipped=True）并记 warning 日志，绝不阻断原 LLM 流程。

    Args:
        event: ``AstrMessageEvent``，提供 ``message_str`` / ``is_private_chat`` /
            ``is_admin`` / ``get_sender_id`` 等访问接口。
        context: ``Context``，透传给 :func:`judge` 用于调用 LLM 与读取会话历史。
        config: :class:`Config` 实例，控制各开关与阈值。
        storage: 存储对象（本函数不直接使用，预留以便后续扩展或日志兜底）。
        matcher: :class:`KeywordMatcher` 实例，提供 `match(text)`。
        group_buffer: :class:`GroupBuffer` 实例，透传给 :func:`judge` 用于取群聊上下文。

    Returns:
        :class:`AuditResult`，由 main 据此决定阻断/提示/写记录。
    """
    try:
        raw_text = getattr(event, "message_str", "") or ""

        # --- 前置豁免（命中即跳过放行，不进入审查）---
        if not config.enabled:
            return AuditResult(skipped=True, raw_text=raw_text)

        if config.audit_group_only:
            # AstrBot 事件 API 为 is_private_chat()；防御性调用，缺失则按"非私聊"处理。
            if _is_private(event):
                return AuditResult(skipped=True, raw_text=raw_text)

        if config.admin_exempt and _is_admin(event):
            return AuditResult(skipped=True, raw_text=raw_text)

        sender_id = _get_sender_id(event)
        whitelist = config.whitelist_users or []
        if sender_id and sender_id in whitelist:
            return AuditResult(skipped=True, raw_text=raw_text)

        # --- 关键词初筛 → 命中后触发 LLM 复核 ---
        if config.keyword_block_enabled:
            matched = matcher.match(raw_text)
            if matched:
                if config.llm_judge_enabled:
                    # 关键词命中后，继续 LLM 复核：合规则放行，不合规才阻断
                    ok, reason, outcome = await judge(
                        event, context, config, group_buffer,
                        matched_keyword=matched,
                    )
                    if ok:
                        if outcome == _JudgeOutcome.LLM_APPROVED:
                            # LLM 明确批准：放行，写记录
                            return AuditResult(
                                blocked=False,
                                reason_type="keyword",
                                matched_keyword=matched,
                                llm_reason=reason,
                                raw_text=raw_text,
                                keyword_cleared_by_llm=True,
                            )
                        # LLM 超时/异常/不可解析：保守放行，不写记录（与兜底路径一致）
                        return AuditResult(blocked=False, raw_text=raw_text)
                    # LLM 明确拒绝：阻断；llm_reason 已填充，reason_type="keyword"
                    # （前端表格在 llm_reason 非空时一并展示，可区分纯关键词阻断）
                    return AuditResult(
                        blocked=True,
                        reason_type="keyword",
                        matched_keyword=matched,
                        llm_reason=reason,
                        raw_text=raw_text,
                    )
                # LLM 复核未开启：直接阻断
                return AuditResult(
                    blocked=True,
                    reason_type="keyword",
                    matched_keyword=matched,
                    raw_text=raw_text,
                )

        # --- LLM 兜底判定（仅关键词未命中时）---
        if config.llm_judge_enabled:
            # judge 已在内部消化超时/异常并返回 (True, "", outcome)（放行），
            # 故这里仅在 not ok 时阻断。outcome 在此路径不影响逻辑。
            ok, reason, _outcome = await judge(event, context, config, group_buffer)
            if not ok:
                return AuditResult(
                    blocked=True,
                    reason_type="llm",
                    llm_reason=reason or "",
                    raw_text=raw_text,
                )

        # --- 全部通过：放行 ---
        return AuditResult(blocked=False, raw_text=raw_text)

    except Exception as exc:  # noqa: BLE001 - 顶层兜底：审查异常不得影响原 LLM 流程
        logger.warning(f"llm_guard 审查过程发生异常，已放行: {exc}")
        # 尽量保留原文便于排查；拿不到也不影响放行决策。
        try:
            raw = getattr(event, "message_str", "") or ""
        except Exception:  # noqa: BLE001
            raw = ""
        return AuditResult(skipped=True, raw_text=raw)


def _is_private(event) -> bool:
    """判断事件是否为私聊，按 AstrBot 实际 API ``is_private_chat()`` 调用。

    若事件对象缺失该方法（极端兼容场景），保守返回 False（视为非私聊，继续审查），
    避免因属性缺失误把所有消息豁免。
    """
    fn = getattr(event, "is_private_chat", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return False


def _is_admin(event) -> bool:
    """判断发送者是否为管理员，调用事件 ``is_admin()``；缺失或异常返回 False。"""
    fn = getattr(event, "is_admin", None)
    if not callable(fn):
        return False
    try:
        return bool(fn())
    except Exception:  # noqa: BLE001
        return False


def _get_sender_id(event) -> str:
    """获取发送者 ID，调用事件 ``get_sender_id()``；缺失或异常返回空串。"""
    fn = getattr(event, "get_sender_id", None)
    if not callable(fn):
        return ""
    try:
        return str(fn() or "")
    except Exception:  # noqa: BLE001
        return ""

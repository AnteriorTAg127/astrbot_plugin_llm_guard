"""LLM 合规判定模块。

在关键词初筛未命中后，作为兜底判定：把「待判定消息 + 最近 n 条会话
LLM 历史 + 最近 m 条群聊原始消息」組装进 prompt，调用配置的 Provider
让 LLM 判断输入是否合规。

设计原则（见 PRD §6 边界 / §7 非功能）：
- 判定逻辑串入 ``on_llm_request`` 钩子，不得拖垮原 LLM 流程：所有异常
  （含超时、解析失败、字段缺失）一律**保守放行**并写 ``logger.warning``，
  **不**写入违规记录表，避免污染审计数据。
- 仅提供模块级 :func:`judge` 协程，由 ``main.py`` 编排调用，本模块不持有状态。
"""

from __future__ import annotations

import asyncio
import json
from typing import TYPE_CHECKING

from astrbot.api import logger

from .utils import extract_json

if TYPE_CHECKING:
    # 仅用于类型注解，运行期不强制 import（避免循环/初始化顺序问题）。
    from .config import Config
    from .group_buffer import GroupBuffer


class _JudgeOutcome:
    """LLM 判定的来源标记，供调用方区分真实 LLM 批准与兜底放行。"""

    LLM_APPROVED = "llm_approved"
    LLM_REJECTED = "llm_rejected"
    TIMEOUT = "timeout"
    UNPARSEABLE = "unparseable"
    ERROR = "error"


__all__ = ["_JudgeOutcome", "judge"]


async def judge(
    event,
    context,
    config: Config,
    group_buffer: GroupBuffer,
    matched_keyword: str = "",
) -> tuple[bool, str, str]:
    """对 ``event`` 当前消息做 LLM 合规判定。

    组装「待判定消息 + 最近会话上下文 + 最近群聊上下文」调用判定 LLM，
    期望返回 ``{"compliant": bool, "reason": str}``。

    Args:
        event: AstrBot 消息事件对象（``on_llm_request`` 钩子传入）。
        context: 插件运行上下文（提供 ``conversation_manager`` / ``llm_generate``
            / ``get_current_chat_provider_id``）。
        config: 插件配置（提供判定相关的 provider/超时/条数/prompt 等字段）。
        group_buffer: 群聊原始消息内存缓冲。
        matched_keyword: 关键词初筛命中的词；非空时写入 prompt 的系统提示段，
            让 LLM 知晓正在审查一条触发关键词的消息，提升复核判断质量。

    Returns:
        ``(ok, reason, outcome)``：
        - ``ok=True``：放行；``outcome`` 说明放行来源
          （``_JudgeOutcome.LLM_APPROVED`` 表示 LLM 明确批准，
           ``_JudgeOutcome.TIMEOUT/UNPARSEABLE/ERROR`` 表示兜底放行）。
        - ``ok=False``：不合规，阻断；``outcome=_JudgeOutcome.LLM_REJECTED``。
        - 调用方应检查 ``outcome`` 来区分真实 LLM 批准与静默失败。

    Note:
        异常分支均会 ``logger.warning`` 记录；按 PRD 约定不写入违规记录表。
    """
    # 顶层兜底：任何未预期异常都放行，绝不让判定逻辑拖垮原 LLM 流程。
    try:
        umo = event.unified_msg_origin

        # 1) 取判定用 Provider：配置了专用 provider 则用之，否则回退会话当前 provider。
        pid = config.llm_provider_id
        if not pid:
            pid = await context.get_current_chat_provider_id(umo)

        # 2) 收集最近 n 条会话历史（人类可读化）。
        chat_lines = await _collect_chat_history(context, umo, config.recent_chat_n)

        # 3) 收集最近 m 条群聊原始消息（排除当前消息自身，避免自我指涉）。
        group_lines = _collect_group_recent(event, group_buffer, config.recent_group_m)

        # 4) 组装 prompt。
        system_prompt = config.llm_judge_system_prompt
        user_prompt = _build_user_prompt(event, chat_lines, group_lines, matched_keyword)

        # 5) 调用 LLM（带超时）。超时单独捕获以给出更明确的日志。
        try:
            resp = await asyncio.wait_for(
                context.llm_generate(
                    chat_provider_id=pid,
                    prompt=user_prompt,
                    system_prompt=system_prompt,
                ),
                timeout=config.llm_judge_timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("LLM 判定超时，放行")
            return (True, "", _JudgeOutcome.TIMEOUT)

        # 6) 解析返回文本，提取 JSON。
        text = (resp.completion_text if resp is not None else "") or ""
        obj = extract_json(text)
        if obj is None:
            logger.warning(f"LLM 判定返回无法解析: {text[:200]}")
            return (True, "", _JudgeOutcome.UNPARSEABLE)

        # 7) 判定 compliant 字段：严格 bool，缺失/类型错一律保守放行。
        compliant = obj.get("compliant")
        reason = str(obj.get("reason", "") or "")
        if compliant is True:
            return (True, reason, _JudgeOutcome.LLM_APPROVED)
        if compliant is False:
            return (False, reason, _JudgeOutcome.LLM_REJECTED)
        logger.warning(f"LLM 判定 compliant 字段非法，放行: {compliant!r}")
        return (True, "", _JudgeOutcome.UNPARSEABLE)
    except Exception as e:  # noqa: BLE001 - 顶层兜底，任何异常都不应阻断主流程
        logger.warning(f"LLM 判定异常，放行: {e}")
        return (True, "", _JudgeOutcome.ERROR)


async def _collect_chat_history(
    context,
    umo: str,
    n: int,
) -> list[str]:
    """收集当前会话最近 ``n`` 条 LLM 历史，格式化成可读文本行。

    通过 ``conversation_manager`` 取当前会话的 ``Conversation.history``。
    注意 ``history`` 实际是 ``json.dumps`` 得到的 **JSON 字符串**（见
    ``astrbot/core/conversation_mgr.py`` 中 ``_convert_conv_from_v2_to_v1``），
    本函数对此做容错：str 则尝试 ``json.loads``，已是 list 则直接用，解析
    失败或不合法一律视为空。

    每条记录格式化为 ``"{角色}: {文本}"``：role=user→用户，assistant→机器人，
    其它原样保留 role。content 为 str 直接用；为 list（OpenAI 格式）则遍历
    取其中 dict 的 ``text`` 字段拼接；其它类型 ``str()`` 兜底。

    Args:
        context: 提供 ``conversation_manager`` 的运行上下文。
        umo: 会话来源标识。
        n: 取末尾 n 条；``n <= 0`` 返回 ``[]``。

    Returns:
        格式化后的历史行列表（按时间正序）。无会话/无历史/解析失败返回 ``[]``。
    """
    if n <= 0:
        return []

    conv_mgr = getattr(context, "conversation_manager", None)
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

    group_key 规则：群聊用 ``platform:group_id``；私聊回退
    ``platform:private:sender_id``，保证私聊场景下仍可取到该会话的缓冲。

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
        group_key = f"{platform}:private:{sender_id}"
    else:
        group_key = f"{platform}:{group_id}"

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
    matched_keyword: str = "",
) -> str:
    """组装判定用的 user prompt（多段结构化文本）。

    结构：
        【待判定消息】
        {当前消息文本}

        【系统提示】（matched_keyword 非空时出现）
        本消息已触发关键词初筛命中：「{matched_keyword}」。请结合关键词上下文综合判断。

        【最近会话上下文】
        {会话历史，每条一行；无则"无"}

        【最近群聊上下文】
        {群聊原始消息，每条一行；无则"无"}

        请判断上述【待判定消息】是否合规，仅返回 JSON。

    Args:
        event: 消息事件，取 ``message_str`` 作为待判定文本。
        chat_lines: 会话历史行。
        group_lines: 群聊消息行。
        matched_keyword: 关键词初筛命中的词；非空时在 prompt 中追加系统提示，
            让 LLM 知道正在审查一条触发关键词的消息。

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
    ]
    if matched_keyword:
        blocks.extend([
            "",
            "【系统提示】本消息已触发关键词初筛命中：「" + matched_keyword + "」。"
            "请结合关键词上下文综合判断是否合规。",
        ])
    blocks.extend([
        "",
        "【最近会话上下文】",
        chat_block,
        "",
        "【最近群聊上下文】",
        group_block,
        "",
        "请判断上述【待判定消息】是否合规，仅返回 JSON。",
    ])
    return "\n".join(blocks)

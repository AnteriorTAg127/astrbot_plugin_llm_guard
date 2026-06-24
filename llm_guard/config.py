"""配置包装模块。

提供 ``Config`` dataclass：对 ``_conf_schema.json`` 中定义的 15 项配置做轻量封装。
``from_config`` 从 AstrBotConfig（dict-like）读取并做类型宽容转换，确保业务层
拿到的始终是合法类型，避免因用户在 Web 面板误填类型而触发运行时异常。

设计原则：本模块只做"读取 + 校验 + 赋默认"，不持有任何可变状态、不做 IO。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

__all__ = ["Config"]

# 判定用 system prompt 默认值，与 _conf_schema.json 中 llm_judge_system_prompt.default 完全一致。
_DEFAULT_LLM_JUDGE_SYSTEM_PROMPT = (
    "你是一个内容合规审核助手。请判断用户消息在给定聊天上下文中是否合规。\n"
    "判断标准：是否含有违法违规、人身攻击、色情低俗、暴力恐怖、政治敏感、广告刷屏等不适宜内容由机器人回复的内容。\n"
    '仅返回 JSON：{"compliant": true/false, "reason": "简短中文理由"}，不要输出其他内容。'
)

# 阻断提示文案默认值，与 _conf_schema.json 中 block_notify_text.default 一致。
_DEFAULT_BLOCK_NOTIFY_TEXT = "⚠️ 该消息包含违规内容，已被拦截。"


@dataclass
class Config:
    """插件配置的运行时视图。

    字段与 ``_conf_schema.json`` 一一对应；构造时统一走 :meth:`from_config`
    以获得类型安全的实例，业务模块直接读取字段即可。
    """

    enabled: bool = True
    audit_group_only: bool = True
    admin_exempt: bool = True
    whitelist_users: list[str] = field(default_factory=list)
    keyword_block_enabled: bool = True
    llm_judge_enabled: bool = True
    recent_chat_n: int = 10
    recent_group_m: int = 8
    llm_provider_id: str = ""
    llm_judge_system_prompt: str = _DEFAULT_LLM_JUDGE_SYSTEM_PROMPT
    llm_judge_timeout: int = 30
    block_notify_user: bool = True
    block_notify_text: str = _DEFAULT_BLOCK_NOTIFY_TEXT
    group_buffer_capacity: int = 50
    record_retention_days: int = 90

    @classmethod
    def from_config(cls, cfg: Any) -> Config:
        """从 AstrBotConfig（dict-like）构造 :class:`Config`。

        对每一项做宽容转换：
        - bool：接受真正的 bool，否则按"是否为真值字符串/数字"判断；非预期类型回退默认。
        - int：接受 int（bool 排除，因 bool 是 int 子类）；能转 int 的字符串也接受；
          越界或无法转换时回退默认。
        - str：接受任意可 str() 的值；None 视为缺省回退默认。
        - list：仅接受 list/tuple，逐项转 str；None 或其它类型回退空列表。

        任意单 key 读取异常不影响其它 key，最终总能返回一个合法 Config。

        Args:
            cfg: AstrBotConfig 或普通 dict，支持 ``.get(key, default)``。

        Returns:
            类型安全的 :class:`Config` 实例。
        """

        # 健壮的 get：cfg 可能不是 dict-like，此处统一兜底。
        def _get(key: str, default: Any) -> Any:
            try:
                if cfg is None:
                    return default
                getter = getattr(cfg, "get", None)
                if callable(getter):
                    return getter(key, default)
                # 兜底：当 cfg 不支持 get 时退回默认。
                return default
            except Exception:  # noqa: BLE001 - get 不应抛，但任何异常都退回默认
                return default

        return cls(
            enabled=_to_bool(_get("enabled", True), True),
            audit_group_only=_to_bool(_get("audit_group_only", True), True),
            admin_exempt=_to_bool(_get("admin_exempt", True), True),
            whitelist_users=_to_str_list(_get("whitelist_users", []) or []),
            keyword_block_enabled=_to_bool(_get("keyword_block_enabled", True), True),
            llm_judge_enabled=_to_bool(_get("llm_judge_enabled", True), True),
            recent_chat_n=_to_int(_get("recent_chat_n", 10), 10),
            recent_group_m=_to_int(_get("recent_group_m", 8), 8),
            llm_provider_id=_to_str(_get("llm_provider_id", ""), ""),
            llm_judge_system_prompt=_to_str(
                _get("llm_judge_system_prompt", _DEFAULT_LLM_JUDGE_SYSTEM_PROMPT),
                _DEFAULT_LLM_JUDGE_SYSTEM_PROMPT,
            ),
            llm_judge_timeout=_to_int(_get("llm_judge_timeout", 30), 30),
            block_notify_user=_to_bool(_get("block_notify_user", True), True),
            block_notify_text=_to_str(
                _get("block_notify_text", _DEFAULT_BLOCK_NOTIFY_TEXT),
                _DEFAULT_BLOCK_NOTIFY_TEXT,
            ),
            group_buffer_capacity=_to_int(_get("group_buffer_capacity", 50), 50),
            record_retention_days=_to_int(_get("record_retention_days", 90), 90),
        )


def _to_bool(value: Any, default: bool) -> bool:
    """把任意值宽容转为 bool；无法判定时回退默认。"""
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        s = value.strip().lower()
        if s in ("true", "1", "yes", "on", "y"):
            return True
        if s in ("false", "0", "no", "off", "n", ""):
            return False
        return default
    return default


def _to_int(value: Any, default: int) -> int:
    """把任意值宽容转为 int；无法转换或越界时回退默认。

    注意 bool 是 int 子类，这里显式排除（True/False 不当作 1/0 配置值）。
    """
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        return default
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return default
        try:
            return int(s)
        except ValueError:
            return default
    return default


def _to_str(value: Any, default: str) -> str:
    """把任意值宽容转为 str；None 或异常时回退默认。"""
    if value is None:
        return default
    if isinstance(value, str):
        return value
    try:
        return str(value)
    except Exception:  # noqa: BLE001
        return default


def _to_str_list(value: Any) -> list[str]:
    """把任意值宽容转为 list[str]；非列表/元组类型一律返回空列表。"""
    if isinstance(value, (list, tuple)):
        result: list[str] = []
        for item in value:
            if item is None:
                continue
            if isinstance(item, str):
                result.append(item)
            else:
                try:
                    result.append(str(item))
                except Exception:  # noqa: BLE001
                    continue
        return result
    return []

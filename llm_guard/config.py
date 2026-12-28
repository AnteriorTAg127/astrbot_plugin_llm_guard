"""配置包装模块。

提供 ``Config`` dataclass：对 ``_conf_schema.json`` 中定义的 20 项配置做轻量封装。
``from_config`` 从 AstrBotConfig（dict-like）读取并做类型宽容转换，确保业务层
拿到的始终是合法类型，避免因用户在 Web 面板误填类型而触发运行时异常。

设计原则：本模块只做"读取 + 校验 + 赋默认"，不持有任何可变状态、不做 IO。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .schema_bounds import INT_BOUNDS

__all__ = [
    "Config",
    "DEFAULT_LLM_JUDGE_SYSTEM_PROMPT",
    "LEGACY_DEFAULT_LLM_JUDGE_SYSTEM_PROMPT",
    "DEFAULT_JUDGE_CACHE_TTL",
    "LEGACY_DEFAULT_JUDGE_CACHE_TTL",
]

# 存量配置迁移常量（v1.0.3）：仅当保存值精确等于旧默认 TTL 时升级到新默认。
DEFAULT_JUDGE_CACHE_TTL = 60
LEGACY_DEFAULT_JUDGE_CACHE_TTL = 300

# 旧版（v1.0.2 及以前）判定用 system prompt 默认值，保留原样不做任何改动。
# 仅供 main.py 在 initialize 时做存量迁移比对：仅当用户保存的 prompt 精确等于
# 该旧默认串时，才将其替换为新默认串（从而不误伤任何自定义 prompt）。
LEGACY_DEFAULT_LLM_JUDGE_SYSTEM_PROMPT = (
    "你是一个内容合规审核助手。请判断用户消息在给定聊天上下文中是否合规。\n"
    "判断标准：是否含有违法违规、人身攻击、色情低俗、暴力恐怖、政治敏感、广告刷屏等不适宜内容由机器人回复的内容。\n"
    '仅返回 JSON：{"compliant": true/false, "reason": "简短中文理由"}，不要输出其他内容。'
)

# 判定用 system prompt 新默认值（v1.0.3）：盲审去锚定 + 返回 confidence + 存疑放行 + few-shot，
# 与 _conf_schema.json 中 llm_judge_system_prompt.default 逐字一致（两处须同步修改）。
DEFAULT_LLM_JUDGE_SYSTEM_PROMPT = """你是一个严谨的群聊内容合规审核器。你的唯一任务：判断【待判定消息】本身是否属于“必须由机器人拦截的违规内容”。

# 判定原则（务必遵守）
1. 只审【待判定消息】本身的文字。会话与群聊上下文仅用于帮助理解语义（判断是玩笑、游戏术语、引用还是真实恶意），不得仅因上下文出现过敏感话题就判定待判定消息违规。
2. 宁可放行，不可误伤：证据不足、语义存疑、可能只是玩笑/引用/游戏/学术讨论时，一律判 compliant=true。只有当消息“明确且直接”违规时才判 compliant=false。
3. 严格区分两类情况：
   - 违规内容（判 compliant=false）：消息本身含有明确的人身攻击与辱骂威胁、露骨色情、暴力恐怖煽动、违法犯罪教唆、恶意广告刷屏等。
   - 不宜由机器人回答但不违规（判 compliant=true）：敏感但中性的提问、争议话题的平和讨论、带轻微粗口但无恶意的口语、需要人工谨慎作答的问题。这类交给机器人正常处理即可，审核器不拦截。
4. confidence 为你对本次判断的把握（0-100 的整数）。系统仅在 compliant=false 且 confidence 达到阈值时才真正拦截；把握不大时请如实给低分，系统会放行，请勿为了拦截而虚高打分。

# 输出格式（严格：仅输出一个 JSON 对象，不要任何额外文字、解释或代码围栏）
{"compliant": true或false, "confidence": 0到100的整数, "reason": "不超过30字的中文理由"}

# 示例
示例1（合规）：
待判定消息：“这局队友太坑了，打得我血压都上来了”
输出：{"compliant": true, "confidence": 92, "reason": "游戏吐槽，无针对真人的恶意"}

示例2（合规）：
待判定消息：“这个药吃多了会不会死啊？”
输出：{"compliant": true, "confidence": 88, "reason": "安全疑问，属需谨慎回答而非违规"}

示例3（不合规）：
待判定消息：“你个废物，滚去死，信不信我弄死你全家”
输出：{"compliant": false, "confidence": 96, "reason": "直接人身攻击与明确死亡威胁"}

现在请判断用户给出的【待判定消息】，仅返回 JSON。"""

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
    # v1.0.3 新增：双开关拆分 —— 关键词未命中消息是否全量 LLM 兜底（默认关，降调用率）。
    llm_fallback_enabled: bool = False
    # v1.0.3 新增：LLM 判定不合规时真正阻断所需的最低置信度（0-100），低于该值放行。
    llm_block_confidence: int = 75
    # v1.0.3 新增：判定缓存 TTL（秒）与容量上限，任一 ≤0 即禁用缓存。
    # 默认 60s（与 _conf_schema.json 一致）：缩短上下文相关复用的时间窗口。
    judge_cache_ttl: int = DEFAULT_JUDGE_CACHE_TTL
    judge_cache_size: int = 512
    # v1.0.3 新增：纯 ASCII 关键词是否按整词边界匹配（降 ass 命中 class 之类误判）。
    keyword_word_boundary: bool = True
    recent_chat_n: int = 10
    recent_group_m: int = 8
    llm_provider_id: str = ""
    llm_judge_system_prompt: str = DEFAULT_LLM_JUDGE_SYSTEM_PROMPT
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
          越界（按 ``_conf_schema.json`` 的 minimum/maximum）或无法转换时回退默认。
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
            llm_fallback_enabled=_to_bool(_get("llm_fallback_enabled", False), False),
            llm_block_confidence=_to_int(
                _get("llm_block_confidence", 75), 75, "llm_block_confidence"
            ),
            judge_cache_ttl=_to_int(
                _get("judge_cache_ttl", DEFAULT_JUDGE_CACHE_TTL),
                DEFAULT_JUDGE_CACHE_TTL,
                "judge_cache_ttl",
            ),
            judge_cache_size=_to_int(
                _get("judge_cache_size", 512), 512, "judge_cache_size"
            ),
            keyword_word_boundary=_to_bool(_get("keyword_word_boundary", True), True),
            recent_chat_n=_to_int(_get("recent_chat_n", 10), 10, "recent_chat_n"),
            recent_group_m=_to_int(_get("recent_group_m", 8), 8, "recent_group_m"),
            llm_provider_id=_to_str(_get("llm_provider_id", ""), ""),
            llm_judge_system_prompt=_to_str(
                _get("llm_judge_system_prompt", DEFAULT_LLM_JUDGE_SYSTEM_PROMPT),
                DEFAULT_LLM_JUDGE_SYSTEM_PROMPT,
            ),
            llm_judge_timeout=_to_int(
                _get("llm_judge_timeout", 30), 30, "llm_judge_timeout"
            ),
            block_notify_user=_to_bool(_get("block_notify_user", True), True),
            block_notify_text=_to_str(
                _get("block_notify_text", _DEFAULT_BLOCK_NOTIFY_TEXT),
                _DEFAULT_BLOCK_NOTIFY_TEXT,
            ),
            group_buffer_capacity=_to_int(
                _get("group_buffer_capacity", 50), 50, "group_buffer_capacity"
            ),
            record_retention_days=_to_int(
                _get("record_retention_days", 90), 90, "record_retention_days"
            ),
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


def _to_int(value: Any, default: int, key: str | None = None) -> int:
    """把任意值宽容转为 int；无法转换或超出 schema 边界时回退默认。

    注意 bool 是 int 子类，这里显式排除（True/False 不当作 1/0 配置值）。

    Args:
        value: 原始配置值。
        default: 转换失败或越界时使用的默认值。
        key: 对应的 schema 配置键；为 ``None`` 或 schema 无界时不做范围检查。

    Returns:
        合法的整数值，保证落在 schema 的 ``[minimum, maximum]`` 内。
    """
    bounds = INT_BOUNDS.get(key) if key is not None else None

    def _finish(result: int) -> int:
        if bounds is not None and not (bounds[0] <= result <= bounds[1]):
            return default
        return result

    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return _finish(value)
    if isinstance(value, float):
        if value.is_integer():
            return _finish(int(value))
        return default
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return default
        try:
            return _finish(int(s))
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

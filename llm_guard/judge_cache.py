"""判定缓存与文本归一化。

本模块提供 :class:`JudgeCache`（内存 LRU+TTL 判定缓存）与
:func:`normalize_text`（文本归一化），用于在 LLM 合规判定前复用
相同消息的历史结论，从而降低重复 LLM 调用。

设计要点：
- 纯内存存储，进程重启即清空（设计使然，不落盘）。
- 缓存主键为 ``sha256(normalize_text(text))``，并由 ``(group_key, sender_id,
  policy_hash, provider_fingerprint)`` 限定作用域：归一化顺带抵御「改大小写/
  改空白」类规避；``policy_hash`` 由调用方基于策略内容计算，策略变更后旧缓存
  自然不再命中（键不同）；``provider_fingerprint`` 隔离不同 Provider/模型，
  避免误用其它模型的结论。会话历史与群聊上下文不作为缓存键组成，历史轻微
  变化不会导致同一文本反复调用 LLM。
- LRU 以 ``collections.OrderedDict`` 维护访问序，TTL 以单调时钟
  （``time.monotonic``，便于测试 monkeypatch）惰性过期。
- 仅依赖标准库 ``hashlib`` / ``re`` / ``time`` / ``collections``。
- 本类为纯数据结构，不做异常兜底；读写异常由调用方（judge）顶层 try 消化。
  运行期 ``max_size`` 变更等场景亦由调用方重建实例处理。
"""

from __future__ import annotations

import collections
import hashlib
import re
import time

__all__ = ["JudgeCache", "make_verdict_key", "normalize_text"]

# 连续空白（含换行/制表符）压缩为单空格。
_WHITESPACE_RE = re.compile(r"\s+")


def make_verdict_key(
    group_key: str,
    sender_id: str,
    text: str,
    policy_hash: str,
    provider_fingerprint: str,
) -> str:
    """Build a scope-limited verdict key without requiring a cache instance.

    Used by single-flight when caching is disabled (``judge_cache_ttl=0``), so
    burst coalescing remains independent of cache TTL.
    """

    def _escape(value: str) -> str:
        return value.replace("\\", "\\\\").replace("|", "\\|")

    digest = hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()
    return (
        "|".join(
            _escape(part)
            for part in (group_key, sender_id, policy_hash, provider_fingerprint)
        )
        + f"|{digest}"
    )


def normalize_text(text: str) -> str:
    """归一化文本，用于生成稳定的缓存键。

    依次执行：``strip`` 去首尾空白 → ``casefold`` 大小写折叠 →
    ``re.sub(r"\\s+", " ")`` 将连续空白压缩为单空格。归一化顺带抵御
    「改大小写/改空白」类的判定规避。

    :param text: 待归一化的原始文本。
    :return: 归一化后的字符串；``text`` 非 ``str`` 或为空时返回 ``""``。
    """
    if not isinstance(text, str) or not text:
        return ""
    return _WHITESPACE_RE.sub(" ", text.strip().casefold())


class JudgeCache:
    """内存 LRU+TTL 判定缓存。

    存储项为 ``key -> (expire_at, value)``，其中 ``value`` 为判定结论
    三元组 ``(ok, reason, outcome)``。读取命中时刷新 LRU 序；容量超限时
    淘汰最旧项；过期项在被访问时惰性删除。

    :param max_size: 最大缓存条数，``<= 0`` 时缓存禁用。
    :param ttl_seconds: 存活秒数，``<= 0`` 时缓存禁用。
    """

    def __init__(self, max_size: int, ttl_seconds: int) -> None:
        """初始化缓存。

        :param max_size: 最大缓存条数（``<= 0`` 禁用）。
        :param ttl_seconds: 存活秒数（``<= 0`` 禁用）。
        """
        self._max_size: int = max_size
        self._ttl_seconds: int = ttl_seconds
        # key -> (expire_at_monotonic, (ok, reason, outcome))
        self._data: collections.OrderedDict[
            str, tuple[float, tuple[bool, str, str]]
        ] = collections.OrderedDict()
        # 单调时钟便于测试 monkeypatch；不受系统时间回调影响。
        self._now = time.monotonic

    @property
    def enabled(self) -> bool:
        """缓存是否启用：``max_size > 0`` 且 ``ttl_seconds > 0``。"""
        return self._max_size > 0 and self._ttl_seconds > 0

    def make_key(
        self,
        group_key: str,
        sender_id: str,
        text: str,
        policy_hash: str,
        provider_fingerprint: str = "",
    ) -> str:
        """生成缓存键。

        形如 ``"{group_key}|{sender_id}|{policy_hash}|{provider_fingerprint}|{sha256(归一化文本)}"``。
        文本先归一化再做 sha256 并作为主键，使大小写/空白差异落到同一键；
        会话/群聊历史不参与主缓存键。
        字段中的竖线转义为「反斜杠+竖线」、反斜杠转义为双反斜杠，避免不同字段
        组合拼接出相同字符串（``judge`` 亦会跳过空 sender_id，不跨用户共享结论）。

        :param group_key: 群标识，形如 ``platform:group_id``。
        :param sender_id: 发送者 ID。
        :param text: 消息纯文本（内部先归一化）。
        :param policy_hash: 策略哈希（调用方基于 system_prompt、阈值及上下文条数计算）。
        :param provider_fingerprint: Provider/模型标识，隔离不同判定模型。
        :return: 缓存键字符串。
        """

        return make_verdict_key(
            group_key, sender_id, text, policy_hash, provider_fingerprint
        )

    def get(self, key: str) -> tuple[bool, str, str] | None:
        """按键读取未过期的判定结论。

        命中且未过期：``move_to_end`` 刷新 LRU 序后返回三元组
        ``(ok, reason, outcome)``；已过期：惰性删除该条并返回 ``None``；
        缺失：返回 ``None``。

        :param key: 缓存键（通常由 :meth:`make_key` 生成）。
        :return: 判定结论三元组，或 ``None``（缺失/过期）。
        """
        item = self._data.get(key)
        if item is None:
            return None
        expire_at, value = item
        if self._now() >= expire_at:
            # 惰性过期：访问到才删除
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: str, value: tuple[bool, str, str]) -> None:
        """写入判定结论并刷新 TTL。

        存储为 ``(now + ttl, value)``；键已存在时先 ``move_to_end`` 再覆盖，
        以刷新访问序。写入后若容量超过 ``max_size``，循环 ``popitem(last=False)``
        淘汰最旧项直到不超。

        :param key: 缓存键。
        :param value: 判定结论三元组 ``(ok, reason, outcome)``。
        """
        if key in self._data:
            self._data.move_to_end(key)
        self._data[key] = (self._now() + self._ttl_seconds, value)
        while len(self._data) > self._max_size:
            self._data.popitem(last=False)

    def clear(self) -> None:
        """清空全部缓存。"""
        self._data.clear()

    def __len__(self) -> int:
        """返回当前缓存条数。"""
        return len(self._data)

"""关键词匹配器模块。

提供 ``KeywordMatcher`` 类：在消息进入 LLM 之前对纯文本做确定性关键词初筛。
支持两种关键词：
- 子串包含匹配（plain）
- 正则表达式匹配（预编译，IGNORECASE）

设计原则：构造后只读，``reload`` 整体替换内部引用，``match`` 只读内部结构，
便于 asyncio 单线程并发安全使用。
"""

import re

from astrbot.api import logger


class KeywordMatcher:
    """关键词匹配器。

    关键词在构造 / reload 时完成解析与正则预编译，``match`` 阶段仅做只读查找。

    Attributes:
        _plain: 子串包含项，存储 ``[(原始词, 小写词), ...]``，保留原始词以便命中后返回原样。
        _patterns: 正则项，存储 ``[(原始词, 编译后 Pattern), ...]``。
    """

    def __init__(self, keywords: list[tuple[str, bool]] | None = None) -> None:
        """初始化匹配器。

        Args:
            keywords: 关键词列表，每项为 ``(word, is_regex)``。
                ``is_regex=False`` 时按子串包含匹配（不区分大小写）；
                ``is_regex=True`` 时按正则匹配（带 IGNORECASE，对原始 text search）。
                默认 ``None`` 视为空列表。
        """
        # 子串包含项：[(原始词, 小写词)]，保留原始词以便命中时原样返回。
        self._plain: list[tuple[str, str]] = []
        # 正则项：[(原始词, 编译后 Pattern)]。
        self._patterns: list[tuple[str, re.Pattern[str]]] = []

        if keywords:
            self._build(keywords)

    def _build(self, keywords: list[tuple[str, bool]]) -> None:
        """把关键词列表解析为内部结构（调用方负责重置列表）。"""
        for word, is_regex in keywords:
            if not isinstance(word, str) or not word:
                # 空字符串或非字符串关键词无意义，跳过。
                continue
            if is_regex:
                try:
                    pattern = re.compile(word, re.IGNORECASE)
                except re.error:
                    # 正则编译失败：仅告警并跳过该项，不影响其它关键词与整体可用性。
                    logger.warning(f"正则关键词编译失败，已跳过: {word}")
                    continue
                self._patterns.append((word, pattern))
            else:
                # 子串项：存原始词与对应小写词，命中后返回原始词。
                self._plain.append((word, word.lower()))

    def reload(self, keywords: list[tuple[str, bool]]) -> None:
        """整体替换内部关键词集合（重新编译正则）。

        通过替换内部列表引用实现 ``reload``；asyncio 单线程下无需加锁，
        旧引用若仍被 match 读取则读到的是替换前的快照，不存在撕裂读。

        Args:
            keywords: 新的关键词列表，每项为 ``(word, is_regex)``。
        """
        # 先构建到临时列表，整体替换引用，避免构建中途 match 读到半成品。
        plain: list[tuple[str, str]] = []
        patterns: list[tuple[str, re.Pattern[str]]] = []
        for word, is_regex in keywords:
            if not isinstance(word, str) or not word:
                continue
            if is_regex:
                try:
                    pattern = re.compile(word, re.IGNORECASE)
                except re.error:
                    logger.warning(f"正则关键词编译失败，已跳过: {word}")
                    continue
                patterns.append((word, pattern))
            else:
                plain.append((word, word.lower()))
        self._plain = plain
        self._patterns = patterns

    def match(self, text: str) -> str | None:
        """对文本做关键词匹配，返回首个命中的原始关键词字符串。

        匹配顺序：先子串包含（text 转小写后 in 判断），再正则（对原始 text search）。
        命中返回**原始关键词字符串**（非小写形式）；全部未命中返回 ``None``。

        Args:
            text: 待审查的原始文本（保留原始大小写，正则在 IGNORECASE 下匹配）。

        Returns:
            命中的原始关键词字符串，或 ``None``。
        """
        if not isinstance(text, str) or not text:
            # 空字符串或非字符串直接放行（无命中）。
            return None

        # 子串包含检查：用小写后的 text 与各 plain 小写项比较。
        text_lower = text.lower()
        for orig, lower in self._plain:
            if lower in text_lower:
                return orig

        # 正则检查：对原始 text search（Pattern 带 IGNORECASE）。
        for orig, pattern in self._patterns:
            if pattern.search(text):
                return orig

        return None

    def keywords_count(self) -> int:
        """返回当前生效的关键词总数（子串项 + 正则项）。"""
        return len(self._plain) + len(self._patterns)

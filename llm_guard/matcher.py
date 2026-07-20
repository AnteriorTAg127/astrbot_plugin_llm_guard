"""关键词匹配器模块。

提供 ``KeywordMatcher`` 类：在消息进入 LLM 之前对纯文本做确定性关键词初筛。
支持两种关键词：
- 子串包含匹配（plain）
- 正则表达式匹配（预编译，IGNORECASE）

plain 词还支持可选的整词边界匹配（``word_boundary``）：开启后，纯 ASCII plain 词
会被编译为 ``\\b...\\b`` 整词正则，避免 ``ass`` 命中 ``class`` 这类子串误判。

设计原则：构造后只读，``reload`` 整体替换内部引用，``match`` 只读内部结构，
便于 asyncio 单线程并发安全使用。
"""

import re

from astrbot.api import logger


class KeywordMatcher:
    """关键词匹配器。

    关键词在构造 / reload 时完成解析与正则预编译，``match`` 阶段仅做只读查找。

    ``word_boundary`` 控制 plain 词（``is_regex=False``）的匹配策略：

    - 开启（默认）时，**纯 ASCII** plain 词被编译为 ``\\b + re.escape(word) + \\b``
      整词正则（IGNORECASE），存入正则项表，避免 ``ass`` 命中 ``class`` 等子串误判；
    - 非 ASCII plain 词（如中文，无天然词边界概念）**不受该选项影响**，始终按
      子串包含匹配；
    - 这是纯内存匹配策略，**不影响** DB 中的 ``is_regex`` 标志与前端展示。

    Attributes:
        _word_boundary: 是否对纯 ASCII plain 词启用整词边界匹配。
        _plain: 子串包含项，存储 ``[(原始词, 小写词), ...]``，保留原始词以便命中后返回原样。
        _patterns: 正则项，存储 ``[(原始词, 编译后 Pattern), ...]``。
    """

    def __init__(
        self,
        keywords: list[tuple[str, bool]] | None = None,
        word_boundary: bool = True,
    ) -> None:
        """初始化匹配器。

        Args:
            keywords: 关键词列表，每项为 ``(word, is_regex)``。
                ``is_regex=False`` 时为 plain 词（匹配策略见 ``word_boundary``）；
                ``is_regex=True`` 时按正则匹配（带 IGNORECASE，对原始 text search）。
                默认 ``None`` 视为空列表。
            word_boundary: 是否对纯 ASCII plain 词启用整词边界匹配，默认 ``True``。
                仅影响 ``is_regex=False`` 且 ``word.isascii()`` 的词；
                非 ASCII plain 词（如中文）不受影响，始终子串包含匹配。
        """
        self._word_boundary = word_boundary
        # 子串包含项：[(原始词, 小写词)]，保留原始词以便命中时原样返回。
        self._plain: list[tuple[str, str]] = []
        # 正则项：[(原始词, 编译后 Pattern)]。
        self._patterns: list[tuple[str, re.Pattern[str]]] = []

        if keywords:
            self._plain, self._patterns = self._build(keywords)

    def _build(
        self, keywords: list[tuple[str, bool]]
    ) -> tuple[list[tuple[str, str]], list[tuple[str, re.Pattern[str]]]]:
        """把关键词列表解析为内部结构，返回两个全新列表 ``(plain, patterns)``。

        plain 词（``is_regex=False``）的处理取决于 ``self._word_boundary``：

        - 开启且该词为纯 ASCII：编译为 ``\\b + re.escape(word) + \\b``（IGNORECASE）
          整词正则，与用户自定义正则同表存储（保留 orig 以便命中原样返回）；
          编译失败（理论不会发生，re.escape 保证安全）则告警并**回退存入子串项**，
          不丢词（fail-open）。
        - 否则（非 ASCII 词如中文，或选项关闭）：按子串包含项存储（不区分大小写）。

        本方法只依赖 ``self._word_boundary``，``__init__`` 与 ``reload`` 共用此实现，
        两处构建行为天然一致。调用方负责把返回值整体赋给内部引用。
        """
        plain: list[tuple[str, str]] = []
        patterns: list[tuple[str, re.Pattern[str]]] = []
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
                patterns.append((word, pattern))
            elif self._word_boundary and word.isascii():
                # 词边界开启的纯 ASCII plain 词：编译为整词正则，与用户自定义正则同表。
                try:
                    pattern = re.compile(r"\b" + re.escape(word) + r"\b", re.IGNORECASE)
                except re.error:
                    # re.escape 已转义元字符，理论不会到此；万一失败则回退子串匹配，不丢词。
                    logger.warning(f"词边界关键词编译失败，回退子串匹配: {word}")
                    plain.append((word, word.lower()))
                    continue
                patterns.append((word, pattern))
            else:
                # 子串项：存原始词与对应小写词，命中后返回原始词。
                plain.append((word, word.lower()))
        return plain, patterns

    def reload(
        self, keywords: list[tuple[str, bool]], word_boundary: bool = True
    ) -> None:
        """整体替换内部关键词集合并更新词边界策略（重新编译正则）。

        通过替换内部列表引用实现 ``reload``；asyncio 单线程下无需加锁，
        旧引用若仍被 match 读取则读到的是替换前的快照，不存在撕裂读。

        Args:
            keywords: 新的关键词列表，每项为 ``(word, is_regex)``。
            word_boundary: 是否对纯 ASCII plain 词启用整词边界匹配，默认 ``True``，
                语义与 ``__init__`` 一致；本次 reload 起对新构建的关键词集合生效。
        """
        # 先更新策略再构建：_build 统一依赖 self._word_boundary。
        self._word_boundary = word_boundary
        # 先构建到临时列表，整体替换引用，避免构建中途 match 读到半成品。
        plain, patterns = self._build(keywords)
        self._plain = plain
        self._patterns = patterns

    def match(self, text: str) -> str | None:
        """对文本做关键词匹配，返回首个命中的原始关键词字符串。

        匹配顺序：先子串包含（text 转小写后 in 判断），再正则（对原始 text search）。
        启用词边界后，纯 ASCII plain 词位于正则项表，在正则阶段匹配（命中的仍是
        同一个原始词，语义不变）；非 ASCII plain 词与 ``word_boundary=False`` 时
        仍在子串阶段匹配。命中返回**原始关键词字符串**（非小写形式）；
        全部未命中返回 ``None``。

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

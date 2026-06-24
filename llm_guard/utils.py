"""公共工具模块。

提供关键词输入解析、统一时间戳、JSON 提取等跨模块共用的小函数。
仅使用标准库，无第三方依赖。
"""

import json
import re
import time

__all__ = ["parse_keyword_input", "now_ms", "extract_json"]


def parse_keyword_input(raw: str) -> tuple[str, bool]:
    """解析关键词输入，决定按子串还是正则存储。

    规则：若 ``raw`` 以 ``/`` 开头且以 ``/`` 结尾且去掉首尾后非空，
    则视为正则，剥离首尾 ``/`` 并返回 ``(stripped, True)``；
    否则按子串包含返回 ``(raw, False)``。

    Args:
        raw: 用户输入的原始关键词字符串。

    Returns:
        ``(word, is_regex)``，``word`` 为实际存储/匹配用的字符串，
        ``is_regex`` 指示是否按正则匹配。
    """
    if not isinstance(raw, str):
        return raw, False
    # 先做 strip，容忍用户复制粘贴时带入的首尾空白
    stripped = raw.strip()
    if len(stripped) >= 3 and stripped.startswith("/") and stripped.endswith("/"):
        inner = stripped[1:-1]
        if inner:  # "/" 这种空内容不算正则
            return inner, True
    return stripped, False


def now_ms() -> int:
    """返回当前时间的毫秒时间戳。"""
    return int(time.time() * 1000)


# 匹配首个 {...} JSON 对象（贪婪到第一个闭合括号，逐层平衡）。
_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> dict | None:
    """从可能含前后噪声的文本中提取首个 JSON 对象并解析为 dict。

    LLM 返回常带有解释文字或 markdown 代码块围栏，此函数尝试：
    1. 先去掉 ```json / ``` 代码围栏；
    2. 用正则抓取首个 ``{...}``；
    3. ``json.loads`` 解析。

    Args:
        text: LLM 返回的原始文本。

    Returns:
        解析成功返回 dict；解析失败或无 JSON 返回 ``None``。
    """
    if not isinstance(text, str) or not text:
        return None
    # 去掉 markdown 代码围栏
    cleaned = text.replace("```json", "").replace("```", "").strip()
    # 优先尝试整段解析（规范返回时最快）
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    # 回退：正则抓取首个 {...}
    # 用平衡花括号扫描，避免贪婪/非贪婪误匹配嵌套。
    start = cleaned.find("{")
    if start == -1:
        return None
    depth = 0
    in_str = False
    escape = False
    for idx in range(start, len(cleaned)):
        ch = cleaned[idx]
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                candidate = cleaned[start : idx + 1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict):
                        return obj
                except (json.JSONDecodeError, ValueError):
                    return None
    return None

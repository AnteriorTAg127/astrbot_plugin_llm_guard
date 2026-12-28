"""进程级可观测性指标计数器。

本模块提供 :class:`Metrics`，用于在插件运行期间累计各路径的调用与
命中计数，支撑 ``GET /metrics`` 端点与 ``/llm_guard status`` 指令的
LLM 调用率、缓存命中率等可观测性展示。

设计要点：
- 纯内存计数，进程重启即清零（可接受，仅反映本次运行的统计）。
- AstrBot 事件处理为 asyncio 单线程模型，``incr`` / ``snapshot`` 均在
  同一事件循环内顺序执行，无并发写入竞争，故用普通 ``dict`` 即可，无需加锁。
- 仅依赖标准库 ``time``。

约定的计数名（调用方按需 ``incr``，本模块不做白名单校验）：

审计级（auditor）::

    audited_total            进入审计流程的消息总数（llm_call_rate 分母）
    skipped_disabled         插件未启用而跳过
    skipped_private          仅审计群聊而私聊跳过
    skipped_admin            管理员豁免跳过
    skipped_whitelist        白名单用户跳过
    skipped_empty            空文本/纯附件短路放行
    keyword_hits             关键词初筛命中数
    blocked_keyword_only     纯关键词阻断（复核关闭时）
    blocked_keyword_llm      关键词命中 + LLM 复核确认违规阻断
    blocked_llm_fallback     兜底 LLM 判定违规阻断
    keyword_cleared          关键词命中但 LLM 复核放行
    passed_clean             未命中且无需兜底，直接放行

LLM 级（judge）::

    llm_calls                实际发起的 LLM 调用数
    cache_hits               判定缓存命中数（命中只计此项，不重复计 approved/rejected）
    single_flight_hits       同键并发判定合并数（复用进行中结论，不计入 cache_hits）
    approved                 LLM 判定合规放行
    rejected                 LLM 判定违规（拒绝）
    low_confidence_released  低置信拒绝被阈值放行
    timeout                  LLM 调用超时
    unparseable              LLM 返回无法解析
    error                    LLM 调用其他异常
"""

from __future__ import annotations

import time

__all__ = ["Metrics", "metrics"]


class Metrics:
    """进程级计数器。

    在 asyncio 单线程环境下以普通 ``dict`` 累计计数，无锁。
    ``snapshot`` 返回计数器拷贝叠加运行时长与关键比率，供只读展示。
    """

    def __init__(self) -> None:
        """初始化计数器。

        记录起始墙钟时间戳（``time.time()``，epoch 毫秒）用于展示启动时刻，
        以及单调时钟起点（``time.monotonic()``）用于计算 uptime——后者不受
        系统时间回调影响，计时更稳健。
        """
        self._counts: dict[str, int] = {}
        self._started_at_ms: int = int(time.time() * 1000)
        self._monotonic_start: float = time.monotonic()

    def incr(self, name: str, n: int = 1) -> None:
        """累加指定计数名。

        :param name: 计数名（约定见模块 docstring，但不做白名单校验）。
        :param n: 累加步长，默认 1；允许一次累加更大整数。
        """
        self._counts[name] = self._counts.get(name, 0) + n

    def snapshot(self) -> dict:
        """返回当前指标的只读快照。

        返回结构为「计数器拷贝」叠加以下字段：

        - ``started_at``: 启动时刻的 epoch **毫秒** 时间戳。
        - ``uptime_seconds``: 自启动以来的运行秒数（``int``，基于单调时钟）。
        - ``ratios``: 比率子字典，均保留 4 位小数（``round``）：

          - ``llm_call_rate = llm_calls / audited_total``，
            ``audited_total`` 为 0 时返回 ``0.0``。
        - ``cache_hit_rate = cache_hits / (llm_calls + cache_hits)``，
          分母为 0 时返回 ``0.0``；``single_flight_hits`` 单独计数，
          不计入 ``cache_hits`` / ``cache_hit_rate``。

        :return: 指标快照字典；计数器部分为拷贝，调用方修改不影响内部状态。
        """
        counts = dict(self._counts)
        audited_total = counts.get("audited_total", 0)
        llm_calls = counts.get("llm_calls", 0)
        cache_hits = counts.get("cache_hits", 0)

        llm_call_rate = round(llm_calls / audited_total, 4) if audited_total else 0.0
        cache_denom = llm_calls + cache_hits
        cache_hit_rate = round(cache_hits / cache_denom, 4) if cache_denom else 0.0

        counts["started_at"] = self._started_at_ms
        counts["uptime_seconds"] = int(time.monotonic() - self._monotonic_start)
        counts["ratios"] = {
            "llm_call_rate": llm_call_rate,
            "cache_hit_rate": cache_hit_rate,
        }
        return counts

    def reset(self) -> None:
        """清零全部计数并重置起始时间（仅供测试使用）。"""
        self._counts.clear()
        self._started_at_ms = int(time.time() * 1000)
        self._monotonic_start = time.monotonic()


# 模块级单例，供 judge/auditor/web_api 共享同一计数实例。
metrics = Metrics()

"""群聊原始消息内存环形缓冲。

本模块提供 :class:`GroupBuffer`，用于在群聊消息到达时实时记录
「发送者昵称 + 纯文本」到内存环形缓冲，供后续 LLM 合规判定
作为群聊上下文使用。

设计要点：
- 纯内存存储，进程重启即丢失（可接受，仅为短期上下文服务）。
- 每个群（以 ``platform:group_id`` 形式的 group_key 标识）独立维护一个
  ``collections.deque``，设置 ``maxlen`` 实现固定容量上限，超出自动丢弃最早消息。
- 仅依赖标准库 ``collections``。
- async 单线程模型下调用方同步访问即可，无需加锁，故所有方法均为普通同步方法。
"""

from __future__ import annotations

import collections


class GroupBuffer:
    """群聊原始消息的内存环形缓冲。

    每个 group_key 对应一个 ``deque``，容量上限为 ``capacity``。
    超出上限时自动丢弃最早的消息（FIFO）。

    :param capacity: 每个群保留的最大消息条数，默认 50。
    """

    def __init__(self, capacity: int = 50) -> None:
        """初始化群缓冲。

        :param capacity: 每个群保留的最大消息条数（>0 才有意义，<=0 时也合法，
            会形成 maxlen<=0 的 deque，record 不会真正保留消息）。
        """
        self._capacity: int = capacity
        # group_key -> deque[(sender_name, text)]，每个 deque maxlen=capacity
        self._data: dict[str, collections.deque[tuple[str, str]]] = {}

    def record(self, group_key: str, sender_name: str, text: str) -> None:
        """追加一条群聊原始消息到指定群的缓冲。

        group_key 形如 ``platform:group_id``。空文本同样照存，以保持消息流完整。

        :param group_key: 群标识，形如 ``platform:group_id``。
        :param sender_name: 发送者昵称。
        :param text: 消息纯文本（空串亦照存）。
        """
        dq = self._data.get(group_key)
        if dq is None:
            # 为新群创建定容 deque
            dq = collections.deque(maxlen=self._capacity)
            self._data[group_key] = dq
        dq.append((sender_name, text))

    def recent(
        self,
        group_key: str,
        m: int,
        exclude_text: str | None = None,
    ) -> list[str]:
        """返回指定群最近的消息，按时间正序（最早→最新）。

        每条格式化为 ``"昵称: 文本"``，最多返回 ``m`` 条。

        若 ``exclude_text`` 非空，则从结果末尾向前查找一条 ``text`` 完全等于
        ``exclude_text`` 的消息并移除（仅移除最末尾的等值一条），用于排除
        「当前正在判定的消息」自身，避免自我指涉。

        :param group_key: 群标识。
        :param m: 最多返回的条数；``m <= 0`` 返回 ``[]``。
        :param exclude_text: 需从结果末尾排除的等值文本，``None`` 或空串表示不排除。
        :return: 格式化后的消息列表，时间正序。群不存在或无消息时返回 ``[]``。
        """
        if m <= 0:
            return []

        dq = self._data.get(group_key)
        if not dq:
            # 群不存在或缓冲为空
            return []

        # 拷贝当前快照（deque 切片或 list 化），避免后续修改影响
        items: list[tuple[str, str]] = list(dq)

        # 排除「当前正在判定的消息」自身：从末尾向前找一条等值的移除
        if exclude_text:
            for i in range(len(items) - 1, -1, -1):
                if items[i][1] == exclude_text:
                    del items[i]
                    break

        # 取最近 m 条（末尾 m 条），再保持时间正序返回
        recent_items = items[-m:] if m < len(items) else items
        return [f"{sender_name}: {text}" for sender_name, text in recent_items]

    def clear(self, group_key: str | None = None) -> None:
        """清空指定群的缓冲；``group_key`` 为 ``None`` 时清空全部群缓冲。

        :param group_key: 指定群标识；``None`` 表示清空全部。
        """
        if group_key is None:
            self._data.clear()
        else:
            self._data.pop(group_key, None)

    def groups(self) -> list[str]:
        """返回当前有缓冲的 group_key 列表。

        :return: group_key 列表（拷贝，调用方修改不影响内部状态）。
        """
        return list(self._data.keys())

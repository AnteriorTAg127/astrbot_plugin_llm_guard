"""SQLite 持久化存储模块。

提供 ``Storage`` 类，负责 llm_guard 插件的违规记录与关键词的持久化读写。

设计要点：
- 使用标准库 ``sqlite3``（同步驱动），通过 ``asyncio.to_thread`` 把阻塞的
  DB 调用放到工作线程执行，避免阻塞事件循环。
- 每个方法内部以短连接方式访问数据库（``sqlite3.connect`` 足够轻量），
  简单可靠，避免跨线程共享连接带来的并发问题。
- 所有 SQL 一律使用 ``?`` 参数化占位，杜绝拼接用户输入。
- 时间戳统一使用毫秒（``int(time.time() * 1000)``）。
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from typing import Any

# violation_records 表的全部业务列（不含自增 id），用于 add_violation 动态拼列。
# 顺序与建表一致，保证 INSERT 列名与占位一一对应。
_VIOLATION_COLUMNS: tuple[str, ...] = (
    "created_at",
    "platform",
    "unified_msg_origin",
    "session_id",
    "group_id",
    "sender_id",
    "sender_name",
    "raw_text",
    "reason_type",
    "matched_keyword",
    "llm_reason",
    "status",
    "note",
)

# 建表 SQL：note 与 status 有默认值，写入时可省略。
_VIOLATION_SCHEMA: str = """\
CREATE TABLE IF NOT EXISTS violation_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at INTEGER,
    platform TEXT,
    unified_msg_origin TEXT,
    session_id TEXT,
    group_id TEXT,
    sender_id TEXT,
    sender_name TEXT,
    raw_text TEXT,
    reason_type TEXT,
    matched_keyword TEXT,
    llm_reason TEXT,
    status TEXT DEFAULT 'pending',
    note TEXT DEFAULT ''
)
"""

_KEYWORDS_SCHEMA: str = """\
CREATE TABLE IF NOT EXISTS keywords (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    keyword TEXT UNIQUE,
    is_regex INTEGER DEFAULT 0,
    created_at INTEGER
)
"""

# 索引 DDL：加速按时间/群/状态的常用查询。
_INDEX_DDL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_violation_created_at ON violation_records(created_at)",
    "CREATE INDEX IF NOT EXISTS idx_violation_group_id ON violation_records(group_id)",
    "CREATE INDEX IF NOT EXISTS idx_violation_status ON violation_records(status)",
)


class Storage:
    """llm_guard 的 SQLite 持久化封装。

    所有对外方法均为 ``async``，内部经 ``asyncio.to_thread`` 在工作线程
    执行同步 SQLite 调用。``db_path`` 由 main 在初始化时传入。
    """

    def __init__(self, db_path: str) -> None:
        """保存数据库文件路径。

        Args:
            db_path: records.db 的绝对路径，所在目录由 init() 自动创建。
        """
        self.db_path: str = db_path

    # ------------------------------------------------------------------
    # 内部同步工具
    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        """建立并返回一个 SQLite 连接。

        ``check_same_thread=False`` 以便在工作线程中打开的连接可用；
        ``row_factory`` 设为 ``sqlite3.Row``，便于以列名取值返回 dict。
        """
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    async def init(self) -> None:
        """创建数据库目录（若不存在）并建表、建索引。

        幂等：表/索引存在则跳过。在插件启动时由 main 调用一次。
        """

        def _do_init() -> None:
            # 确保目录存在（db_path 是文件路径，取其 dirname）。
            db_dir = os.path.dirname(self.db_path)
            if db_dir:
                os.makedirs(db_dir, exist_ok=True)
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(_VIOLATION_SCHEMA)
                    cur.execute(_KEYWORDS_SCHEMA)
                    for ddl in _INDEX_DDL:
                        cur.execute(ddl)
                    conn.commit()
                finally:
                    cur.close()
            finally:
                conn.close()

        await asyncio.to_thread(_do_init)

    # ------------------------------------------------------------------
    # 违规记录：增删改查
    # ------------------------------------------------------------------
    async def add_violation(self, record: dict[str, Any]) -> int:
        """写入一条违规记录，返回自增 id。

        Args:
            record: 业务字段字典，键名见 ``_VIOLATION_COLUMNS``。
                - ``created_at`` 未给则取当前毫秒时间戳；
                - ``status`` / ``note`` 未给时用表默认值（pending / 空串），
                  此处显式补默认以保持显式可读。

        Returns:
            新插入记录的 ``id``。
        """
        # 组装列与值：仅取已定义的业务列，缺省项补默认。
        cols: list[str] = []
        vals: list[Any] = []
        for col in _VIOLATION_COLUMNS:
            if col in record:
                cols.append(col)
                vals.append(record[col])
            elif col == "created_at":
                cols.append(col)
                vals.append(int(time.time() * 1000))
            elif col == "status":
                cols.append(col)
                vals.append("pending")
            elif col == "note":
                cols.append(col)
                vals.append("")
            # 其余列未给则不写入（交由 NULL），保持灵活。
        placeholders = ", ".join("?" for _ in cols)
        col_sql = ", ".join(cols)
        sql = f"INSERT INTO violation_records ({col_sql}) VALUES ({placeholders})"

        def _do() -> int:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql, vals)
                    conn.commit()
                    return int(cur.lastrowid)
                finally:
                    cur.close()
            finally:
                conn.close()

        return await asyncio.to_thread(_do)

    async def list_violations(
        self,
        page: int = 1,
        page_size: int = 20,
        group_id: str | None = None,
        status: str | None = None,
        reason_type: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        """按条件分页查询违规记录。

        各过滤器为 ``None`` 表示不过滤；按 ``created_at`` 降序排列。

        Args:
            page: 页码，从 1 开始。
            page_size: 每页条数。
            group_id: 仅查该群（精确匹配）。
            status: 状态过滤（pending/handled/false_positive/confirmed 等）。
            reason_type: 原因类型（keyword/keyword_llm/keyword_cleared/llm）。
            start_ts: 起始毫秒时间戳（含，>=）。
            end_ts: 截止毫秒时间戳（含，<=）。

        Returns:
            ``(rows, total)``：rows 为 dict 列表，total 为符合条件的总数。
        """
        where_parts: list[str] = []
        params: list[Any] = []
        if group_id is not None:
            where_parts.append("group_id = ?")
            params.append(group_id)
        if status is not None:
            where_parts.append("status = ?")
            params.append(status)
        if reason_type is not None:
            where_parts.append("reason_type = ?")
            params.append(reason_type)
        if start_ts is not None:
            where_parts.append("created_at >= ?")
            params.append(start_ts)
        if end_ts is not None:
            where_parts.append("created_at <= ?")
            params.append(end_ts)
        where_sql = (" WHERE " + " AND ".join(where_parts)) if where_parts else ""

        # 分页参数：page 至少为 1，offset 非负。
        page = max(page, 1)
        page_size = max(page_size, 1)
        offset = (page - 1) * page_size
        list_sql = (
            f"SELECT * FROM violation_records{where_sql} "
            "ORDER BY created_at DESC LIMIT ? OFFSET ?"
        )
        list_params = [*params, page_size, offset]
        count_sql = f"SELECT COUNT(*) FROM violation_records{where_sql}"

        def _do() -> tuple[list[dict[str, Any]], int]:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(count_sql, params)
                    total = int(cur.fetchone()[0])
                    cur.execute(list_sql, list_params)
                    rows = [dict(r) for r in cur.fetchall()]
                    return rows, total
                finally:
                    cur.close()
            finally:
                conn.close()

        return await asyncio.to_thread(_do)

    async def get_violation(self, rid: int) -> dict[str, Any] | None:
        """按 id 取单条违规记录，不存在返回 None。"""
        sql = "SELECT * FROM violation_records WHERE id = ?"

        def _do() -> dict[str, Any] | None:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql, (rid,))
                    row = cur.fetchone()
                    return dict(row) if row is not None else None
                finally:
                    cur.close()
            finally:
                conn.close()

        return await asyncio.to_thread(_do)

    async def update_violation_status(
        self,
        rid: int,
        status: str,
        note: str | None = None,
    ) -> None:
        """更新违规记录的状态与（可选）备注。

        Args:
            rid: 记录 id。
            status: 新状态。
            note: 若非 None 则同时更新备注；为 None 时保留原备注。
        """
        if note is None:
            sql = "UPDATE violation_records SET status = ? WHERE id = ?"
            params: list[Any] = [status, rid]
        else:
            sql = "UPDATE violation_records SET status = ?, note = ? WHERE id = ?"
            params = [status, note, rid]

        def _do() -> None:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql, params)
                    conn.commit()
                finally:
                    cur.close()
            finally:
                conn.close()

        await asyncio.to_thread(_do)

    async def delete_violation(self, rid: int) -> None:
        """按 id 删除一条违规记录。"""

        def _do() -> None:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute("DELETE FROM violation_records WHERE id = ?", (rid,))
                    conn.commit()
                finally:
                    cur.close()
            finally:
                conn.close()

        await asyncio.to_thread(_do)

    # ------------------------------------------------------------------
    # 清理与统计
    # ------------------------------------------------------------------
    async def clear_expired(self, now_ts: int, retention_days: int) -> None:
        """清理超过保留期的违规记录。

        Args:
            now_ts: 当前毫秒时间戳。
            retention_days: 保留天数；0 表示永久保留，直接 return。
        """
        if retention_days <= 0:
            return
        # 保留期边界（毫秒）：早于此时间点的视为过期。
        cutoff = now_ts - retention_days * 86400000
        sql = "DELETE FROM violation_records WHERE created_at < ?"

        def _do() -> None:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql, (cutoff,))
                    conn.commit()
                finally:
                    cur.close()
            finally:
                conn.close()

        await asyncio.to_thread(_do)

    async def count_recent(self, hours: int = 24, now_ts: int | None = None) -> int:
        """统计近 N 小时的违规记录总数。

        统计口径（v1.0.3）：仅计入真正的阻断记录（``keyword`` / ``keyword_llm`` /
        ``llm``），排除 ``reason_type='keyword_cleared'`` 的复核放行记录
        （放行不算违规，避免统计虚高）。

        Args:
            hours: 统计窗口小时数。
            now_ts: 当前毫秒时间戳，None 则内部取。
        """
        if now_ts is None:
            now_ts = int(time.time() * 1000)
        cutoff = now_ts - hours * 3600000
        sql = (
            "SELECT COUNT(*) FROM violation_records "
            "WHERE created_at >= ? AND reason_type != 'keyword_cleared'"
        )

        def _do() -> int:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql, (cutoff,))
                    return int(cur.fetchone()[0])
                finally:
                    cur.close()
            finally:
                conn.close()

        return await asyncio.to_thread(_do)

    async def group_stats(self) -> list[dict[str, Any]]:
        """按群聚合统计违规数，返回每个非空 group_id 的计数，按计数降序。

        统计口径（v1.0.3）：与 :meth:`count_recent` 一致，排除
        ``reason_type='keyword_cleared'`` 的复核放行记录（放行不算违规）。
        """
        sql = (
            "SELECT group_id, COUNT(*) AS c FROM violation_records "
            "WHERE group_id != '' AND reason_type != 'keyword_cleared' "
            "GROUP BY group_id ORDER BY c DESC"
        )

        def _do() -> list[dict[str, Any]]:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql)
                    return [
                        {"group_id": r["group_id"], "count": int(r["c"])}
                        for r in cur.fetchall()
                    ]
                finally:
                    cur.close()
            finally:
                conn.close()

        return await asyncio.to_thread(_do)

    # ------------------------------------------------------------------
    # 关键词：CRUD
    # ------------------------------------------------------------------
    async def list_keywords(self) -> list[tuple[int, str, int]]:
        """返回全部关键词，元素为 ``(id, keyword, is_regex)``。"""
        sql = "SELECT id, keyword, is_regex FROM keywords ORDER BY id ASC"

        def _do() -> list[tuple[int, str, int]]:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql)
                    return [(int(r[0]), r[1], int(r[2])) for r in cur.fetchall()]
                finally:
                    cur.close()
            finally:
                conn.close()

        return await asyncio.to_thread(_do)

    async def add_keyword(self, word: str, is_regex: bool) -> bool:
        """新增关键词，唯一约束冲突时返回 False，新增成功返回 True。

        Args:
            word: 关键词文本（``/.../`` 形式由调用方约定为正则，这里原样存）。
            is_regex: 是否按正则匹配。
        """
        sql = "INSERT OR IGNORE INTO keywords (keyword, is_regex, created_at) VALUES (?, ?, ?)"
        created_at = int(time.time() * 1000)
        params: list[Any] = [word, 1 if is_regex else 0, created_at]

        def _do() -> bool:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql, params)
                    conn.commit()
                    # INSERT OR IGNORE 命中唯一约束时不报错但 rowcount=0。
                    return cur.rowcount > 0
                finally:
                    cur.close()
            finally:
                conn.close()

        return await asyncio.to_thread(_do)

    async def remove_keyword(self, word: str) -> bool:
        """按关键词文本删除，返回是否删到了（rowcount > 0）。"""
        sql = "DELETE FROM keywords WHERE keyword = ?"

        def _do() -> bool:
            conn = self._connect()
            try:
                cur = conn.cursor()
                try:
                    cur.execute(sql, (word,))
                    conn.commit()
                    return cur.rowcount > 0
                finally:
                    cur.close()
            finally:
                conn.close()

        return await asyncio.to_thread(_do)

    def close(self) -> None:
        """关闭存储（短连接模式下为空操作，保留接口供 main 调用）。

        当前实现每次方法调用都新建并关闭连接，无单例连接需要释放。
        该方法留着是为了与 main 的 ``terminate()`` 生命周期解耦，
        便于未来切换为单连接实现时无需改动调用方。
        """
        return None

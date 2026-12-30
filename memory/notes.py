"""备忘 / 清单的独立存储（SQLite）：`note_add` / `note_list` 的唯一落盘出口。

设计要点（对应需求方口径：**不向模型暴露真实文件与路径，一切读写只发生在
一套独立存储自己的范围内**）：

- 工具层（`agent_tools/note_tools.py`）的参数 schema 里**没有任何路径参数**：
  模型既看不到存储位置，也无法指定一个。存储位置只来自 `notes.path` 配置
  （经 `expand_config_path` 展开），由各入口在装配阶段注入本类；
- 本类是唯一碰磁盘的角色：建父目录、建库建表、读写全部收敛在**这一个** sqlite
  文件（以及 sqlite 自己可能产生的 `-wal` / `-shm` 临时文件）里，不触碰工作区
  其他任何路径。因此它不需要、也不应该走 workspace 文件工具的路径守卫——
  守卫管的是"模型给路径"的工具，这里模型根本不给路径；
- 写入内容有长度上限、清单名有长度上限：备忘是给"一句话记一下"用的，不是
  文档存储；上限同时防止异常大的观测文本挤占上下文预算。

与 `memory/important.py` 同一套连接策略：每次操作各开一条短连接（见
`_connect`），不维护长连接或连接池。CLI / GUI 是低并发场景，逐次连接换来
"不会长期持锁"，代价只是一次 open/close；webapp 的工作线程各自调用时也天然
线程安全（sqlite 连接不跨线程共享）。

相关文档：docs/config-reference.md 的 `notes` 段、docs/development-progress.md 的工具集。
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

# 缺省清单名：用户没有说"记到哪个清单"时一律进这里，保证 note_list 不带参数
# 就能看到全部缺省位置的备忘。
DEFAULT_LIST_NAME = "default"

# 内容上限：一条备忘应当是一句话；超长的"记录需求"应该走文件/记忆而不是备忘。
MAX_NOTE_CHARS = 500
# 清单名上限：它会出现每条输出的元数据行里，过长会挤占列表可读性。
MAX_LIST_NAME_CHARS = 40
# 列表默认与上限条数：语音/对话场景一次念 20 条已经是极限，防止全量刷屏。
DEFAULT_LIST_LIMIT = 20
MAX_LIST_LIMIT = 100


@dataclass(frozen=True)
class Note:
    """一条备忘的不可变记录。

    `id` 是自增整数（不是 uuid）：它要出现在工具输出里，作为将来
    note_done / note_delete 这类"按条操作"工具的引用凭据，短数字对模型
    与语音播报都更友好。
    """

    id: int
    list_name: str
    text: str
    created_at: str


class NoteStore:
    """备忘的 SQLite 存储；本模块之外没有任何代码直接读写这个库。"""

    def __init__(self, db_path: str = "data/notes.sqlite") -> None:
        self.db_path = Path(db_path)
        # 先建父目录再连库：sqlite3.connect 不会自动创建目录，缺目录会抛
        # OperationalError。构造时就建库建表，让路径错误在启动阶段暴露，
        # 而不是等到第一次记备忘时才炸。
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def add(
        self,
        *,
        text: str,
        list_name: str = DEFAULT_LIST_NAME,
    ) -> Note:
        """新增一条备忘，返回落库后的完整记录。

        写入前完成全部校验（避免脏数据进库）：
        - text / list_name 去掉首尾空白；text 去空白后不能为空（模型经常产出
          纯空格的候选）；两者超长直接抛 `ValueError`，由工具层转成失败观测；
        - list_name 缺省/为空一律归到 `DEFAULT_LIST_NAME`，避免出现空清单名；
        - created_at 记 UTC ISO8601（与 important.py 同一约定：跨时区可比较、
          字典序即时间序），展示层自行截取日期部分。
        """
        text = str(text or "").strip()
        if not text:
            raise ValueError("备忘内容不能为空。")
        if len(text) > MAX_NOTE_CHARS:
            raise ValueError(
                f"备忘内容过长：{len(text)} 字符，上限 {MAX_NOTE_CHARS}。"
                "请拆成多条或缩短内容。"
            )

        list_name = self._normalize_list_name(list_name)
        now = self._now()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO notes (list_name, text, created_at)
                VALUES (?, ?, ?)
                """,
                (list_name, text, now),
            )
            note_id = int(cursor.lastrowid)

        return self.get(note_id)

    def get(self, note_id: int) -> Note:
        """按 id 取一条备忘；找不到抛 `KeyError`（取不到应当显式失败）。"""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM notes WHERE id = ?",
                (int(note_id),),
            ).fetchone()

        if row is None:
            raise KeyError(f"找不到备忘：{note_id}")

        return self._row_to_note(row)

    def list(
        self,
        *,
        list_name: str | None = None,
        query: str | None = None,
        limit: int = DEFAULT_LIST_LIMIT,
    ) -> list[Note]:
        """按可选条件列出备忘，固定**新在前**（`id DESC`）。

        - `list_name` 在 SQL 里过滤（有索引）；给空串视同不过滤；
        - `query` 是大小写不敏感的子串匹配，**在 Python 侧做**而不是 SQL LIKE：
          LIKE 的 `%`/`_` 通配符需要转义处理，而个人助理量级（数百条）全量扫描
          的开销可以忽略，正确性优先；
        - `limit` 先过滤后截断，夹取到 `1..MAX_LIST_LIMIT`；非法值（0/负数/超大）
          不报错，回退到边界值——这是"列表条数"而不是"业务参数"，静默夹取比
          让一轮对话失败更合适。
        """
        params: list[str] = []
        conditions: list[str] = []

        normalized_list = str(list_name or "").strip()
        if normalized_list:
            conditions.append("list_name = ?")
            params.append(normalized_list)

        sql = "SELECT * FROM notes"
        if conditions:
            sql += " WHERE " + " AND ".join(conditions)
        sql += " ORDER BY id DESC"

        with self._connect() as connection:
            rows = connection.execute(sql, params).fetchall()

        notes = [self._row_to_note(row) for row in rows]

        needle = str(query or "").strip().lower()
        if needle:
            notes = [note for note in notes if needle in note.text.lower()]

        try:
            effective_limit = int(limit)
        except (TypeError, ValueError):
            effective_limit = DEFAULT_LIST_LIMIT
        effective_limit = max(1, min(effective_limit, MAX_LIST_LIMIT))
        return notes[:effective_limit]

    def count(self, *, list_name: str | None = None) -> int:
        """当前存储里的备忘条数（可选按清单过滤）；测试与展示用。"""
        params: list[str] = []
        sql = "SELECT COUNT(*) FROM notes"
        normalized_list = str(list_name or "").strip()
        if normalized_list:
            sql += " WHERE list_name = ?"
            params.append(normalized_list)

        with self._connect() as connection:
            row = connection.execute(sql, params).fetchone()

        return int(row[0]) if row is not None else 0

    def _normalize_list_name(self, list_name: str | None) -> str:
        """清单名归一：去空白、空值回默认、超长报错（错误信息带实际长度）。"""
        normalized = str(list_name or "").strip() or DEFAULT_LIST_NAME
        if len(normalized) > MAX_LIST_NAME_CHARS:
            raise ValueError(
                f"清单名过长：{len(normalized)} 字符，上限 {MAX_LIST_NAME_CHARS}。"
            )
        return normalized

    def _row_to_note(self, row: sqlite3.Row) -> Note:
        """SQLite 行 → 冻结 dataclass 的显式映射（与 important.py 同一取向）。"""
        return Note(
            id=int(row["id"]),
            list_name=row["list_name"],
            text=row["text"],
            created_at=row["created_at"],
        )

    def _init_db(self) -> None:
        """建表与建索引；幂等（`IF NOT EXISTS`），构造时无条件调用。"""
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    list_name TEXT NOT NULL,
                    text TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            # 索引与真实查询形状对齐：list() 按 list_name 过滤 + id 倒序取前 N 条。
            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_notes_list_id
                ON notes(list_name, id)
                """
            )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """短连接上下文：正常退出即 `commit`，异常退出丢弃整个事务。

        刻意不做显式 rollback：`sqlite3` 连接关闭时未提交的事务本来就会被丢弃，
        真正要保证的是"异常不会留下半提交状态"。`row_factory = sqlite3.Row`
        让 `_row_to_note` 能按列名取值，不依赖 `SELECT *` 的列顺序。
        """
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        try:
            yield connection
            connection.commit()
        finally:
            connection.close()

    def _now(self) -> str:
        """当前时间的 UTC ISO8601 字符串（约定见 `add` 的 docstring）。"""
        return datetime.now(timezone.utc).isoformat()

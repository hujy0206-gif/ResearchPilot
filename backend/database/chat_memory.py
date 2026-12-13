"""本地研究记忆。项目回合关联图检查点，用户主动保存的偏好单独存储。"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from langgraph.store.sqlite import SqliteStore

from backend.core import constants as C


class ChatMemory:
    """在收藏数据库保存有序回合和论文索引，不复制 PDF 全文。"""

    def __init__(self, path: Path):
        """为已有工作台数据库增量建表。每个项目最多有一条待审批消息。"""
        self.path = path
        self.profile = path.with_name(path.name + ".preferences.sqlite3")
        with closing(sqlite3.connect(path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS chat_turns (
                    id INTEGER PRIMARY KEY, project TEXT NOT NULL, task TEXT UNIQUE NOT NULL,
                    question TEXT NOT NULL, reply TEXT, summary TEXT);
                CREATE UNIQUE INDEX IF NOT EXISTS chat_pending ON chat_turns(project) WHERE reply IS NULL;
                CREATE TABLE IF NOT EXISTS chat_papers (
                    project TEXT, pid TEXT, item TEXT NOT NULL, PRIMARY KEY(project,pid));
            """)

    def preference(self, value: str | None = None) -> str:
        """读取本机用户的跨项目偏好，传字符串覆盖，空串清除。"""
        with SqliteStore.from_conn_string(str(self.profile)) as store:
            store.setup()
            namespace = ("local_user", "research")
            if value is not None:
                store.put(namespace, "preference", {"text": value.strip()[:C.CHAT_PREFERENCE_MAX_CHARS]})
            item = store.get(namespace, "preference")
            return item.value["text"] if item else ""

    def history(self, project: str) -> list[dict]:
        """按时间返回指定项目的人类消息、检查点 ID 和完成的回答。"""
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                "SELECT * FROM chat_turns WHERE project=? ORDER BY id", (project,))]

    def begin(self, project: str, task: str, question: str):
        """在调用任务前登记归属。并发提交由唯一索引拒绝。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO chat_turns(project,task,question) VALUES (?,?,?)", (project, task, question))

    def finish(self, project: str, task: str, reply: str, summary: str, items=()):
        """同一事务封存回复及可再次选择的论文。重复刷新不会覆盖已完成回合。"""
        with closing(sqlite3.connect(self.path)) as db, db:
            if not db.execute("UPDATE chat_turns SET reply=?,summary=? WHERE project=? AND task=? AND reply IS NULL",
                              (reply, summary, project, task)).rowcount:
                return
            for item in items:
                pid = item["paper"]["paper_id"]
                old = db.execute("SELECT item FROM chat_papers WHERE project=? AND pid=?", (project, pid)).fetchone()
                if old and not item.get("pdf_key"):
                    item = {**item, "pdf_key": json.loads(old[0]).get("pdf_key")}
                db.execute("INSERT OR REPLACE INTO chat_papers VALUES (?,?,?)", (project, pid, json.dumps(item)))

    def materials(self, project: str) -> dict:
        """按论文 ID 返回本项目可复用的材料，包括先前搜索的候选。"""
        with closing(sqlite3.connect(self.path)) as db:
            return {pid: json.loads(item) for pid, item in db.execute(
                "SELECT pid,item FROM chat_papers WHERE project=? ORDER BY rowid DESC", (project,))}

    def topic(self, project: str, question: str, follow: bool) -> str:
        """当前请求优先，按剩余预算加入用户偏好及最近成功回合，避免全文进入提示。"""
        parts = [question.strip()]
        preference = self.preference()
        if preference:
            parts.append("研究偏好：" + preference)
        if follow:
            recent = [row for row in self.history(project) if row["summary"]][-C.CHAT_CONTEXT_TURNS:]
            for row in reversed(recent):
                parts.append("前次问题：" + row["question"][:C.CHAT_CONTEXT_ITEM_CHARS] +
                             "；结果：" + row["summary"][:C.CHAT_CONTEXT_ITEM_CHARS])
        background = C.CHAT_CONTEXT_SEPARATOR + "\n".join(parts[1:]) if parts[1:] else ""
        return (parts[0] + background)[:C.SEARCH_TOPIC_MAX_CHARS]


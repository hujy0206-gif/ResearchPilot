"""提供 SQLite 论文收藏的持久化操作。

模块职责
    导出 ProjectLibrary，按项目读写标准论文。
"""

import sqlite3
from contextlib import closing
# 导入 closing：它把任意对象包装成上下文管理器，退出时调用对象的 close()
# 实现了_enter_和_exit_的就是上下文管理器
from pathlib import Path

from backend.database.paper import Paper


class ProjectLibrary:
    """以项目名隔离本地收藏，对同一论文重复收藏时更新元数据。

    构造参数与字段
        path 为数据库路径。按 DOI 或论文 ID 更新收藏，projects 与 papers 分别查询项目和论文。

    构造结果
        ProjectLibrary 类型的实例。
    """

    def __init__(self, path: Path):
        """初始化此对象并确定后续调用的依赖。

        参数
            path：本地 SQLite 收藏文件路径。

        返回
            None。需要时创建父目录和收藏表。
        """

        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path)) as db, db:
            #第二个db负责退出时提交或者回滚事务
            db.execute(
                "CREATE TABLE IF NOT EXISTS collection (project TEXT, paper_id TEXT, paper TEXT,"
                " PRIMARY KEY (project, paper_id))"
            )

            db.execute("CREATE TABLE IF NOT EXISTS projects (name TEXT PRIMARY KEY)")

    def create_project(self, name: str) -> str:
        """登记空项目并返回规范名称。重复创建会打开同名项目。"""
        from backend.core.constants import PROJECT_NAME_MAX_CHARS
        name = name.strip()
        if not name or len(name) > PROJECT_NAME_MAX_CHARS:
            raise ValueError("请输入有效的项目名称。")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR IGNORE INTO projects VALUES (?)", (name,))
        return name

    def save(self, project: str, paper: Paper) -> None:
        """单事务写入收藏，重复写入更新同一项目中的同一记录。

        参数
            project：项目名称。
            paper：要收藏或更新的论文。

        返回
            None。在单事务内插入或更新同一项目的记录。
        """
        key = f"doi:{paper.doi}" if paper.doi else paper.paper_id
        with closing(sqlite3.connect(self.path)) as db, db:
            # 在本地 SQLite 中执行参数化查询或写入。
            db.execute(
                "INSERT INTO collection VALUES (?, ?, ?) ON CONFLICT(project, paper_id)"
                " DO UPDATE SET paper = excluded.paper",
                (project, key, paper.model_dump_json()),
                #当复合主键冲突时，更新（检索时已经合并）
            )

    def projects(self) -> list[str]:
        """读取有收藏记录的项目名称。

        参数
            无显式参数。

        返回
            去重后按名称排序的项目名列表。
        """
        with closing(sqlite3.connect(self.path)) as db:
            #SELECT DISTINCT project选出不重复的项目名
            # [2026-12-10 · 2026-12-10-1840-research-chat] 兼容只有收藏记录的旧项目。
            # return [row[0] for row in db.execute("SELECT DISTINCT project FROM collection ORDER BY project")]
            return [row[0] for row in db.execute("SELECT name FROM projects UNION SELECT project FROM collection ORDER BY 1")]

    def papers(self, project: str) -> list[Paper]:
        """读取指定项目中的论文，最近加入的排在前面。

        参数
            project：要读取的项目名称。

        返回
            最近加入记录优先的 Paper 列表。
        """
        with closing(sqlite3.connect(self.path)) as db:
            return [Paper.model_validate_json(row[0]) for row in db.execute(
                "SELECT paper FROM collection WHERE project = ? ORDER BY rowid DESC", (project,)
            )]


"""按任务 ID 保存和恢复 LangGraph 工作流进度。

同一数据目录中的任务共用 checkpoints.sqlite3。
LangGraph 用 thread_id 区分任务，进程重启后可凭原任务 ID 读取最近保存的状态。
任务等待审批时用 resume 提交决定；
有待执行节点且没有挂起审批时，可用 retry 从检查点继续运行。
"""

from pathlib import Path
from threading import RLock  
from uuid import UUID, uuid4  # 导入 UUID 解析和 随机ID生成

# SqliteSaver 让 LangGraph 把每个任务的状态和待执行位置写入本地 SQLite。
from langgraph.checkpoint.sqlite import SqliteSaver
# Command 封装交给图的恢复指令，例如把审批结果送回 interrupt()
from langgraph.types import Command

# 图定义在 agent 层。此处只构建并调用图，具体的规划、检索和审批规则由各节点实现。
from backend.agent.graph import build_graph

from backend.core import constants
from backend.tools.paper_documents import PaperDocuments

# 本进程内所有任务共用这把锁。执行图期间一直持锁，其他任务读取快照也要等待。
_TASK_LOCK = RLock()

def _config(task_id: str) -> dict:
    """把界面提供的任务 ID 转成每次调用 LangGraph 时复用的配置。
    参数task_id：可作 UUID 解析的外部任务 ID。
    返回含线程 ID、并发预算和递归预算的 LangGraph 配置。
    """
    
    task_id = UUID(task_id.strip()).hex  # UUID格式校验
    # thread_id 是检查点的任务标识。同一个 ID 查到同一任务的进度。
    return {"configurable": {"thread_id": task_id},
            "max_concurrency": constants.SEARCH_MAX_WORKERS,
            "recursion_limit": constants.WORKFLOW_RECURSION_LIMIT}

class ResearchTasks:
    """本地单进程服务，用短生命周期的 SQLite 连接读取和恢复任务。
    构造参数与字段
        data_dir 是附件和 SQLite 检查点父目录。构造时返回服务实例，具体操作各自管理 SQLite 连接。
    """
    # 构造对象时记录存放位置，数据库连接在具体方法里面打开。
    def __init__(self, data_dir: Path):
        """初始化此对象并确定后续调用的依赖。data_dir：附件、检查点等运行文件的统一父目录。
        """
        self.database = data_dir / "checkpoints.sqlite3" # checkpoint数据库路径
        self.documents = PaperDocuments(data_dir / "uploads") # 上传文档目录

    def start(self, task_id: str, topic: str, mode: str, attachments: list[dict], *,
              feature: str = "workflow", action: str = "analyze", demo: bool = False) -> None:
        """用初始状态启动工作流。同一任务 ID 已有业务状态时拒绝覆盖。

        参数
            task_id：新的 UUID 任务标识。
            topic：当前任务目标或问题。
            mode：用户指定的执行模式。
            attachments：传给工作流的附件描述列表。
            feature：功能入口标识。
            action：文档任务的分析或问答动作。
            demo：是否启用合成搜索结果。

        返回
            None。首次运行图并保存检查点，遇到人工审批时返回。
        """
        # 新建和恢复都用同一个配置函数，让任务 ID 的格式与图的执行限制一致。
        config = _config(task_id)
        self.database.parent.mkdir(parents=True, exist_ok=True)
       
        # 进入 with 时先取进程锁，再打开 SQLite 连接并取得 saver，退出时自动关闭连接并释放锁。
        with _TASK_LOCK, SqliteSaver.from_conn_string(str(self.database)) as saver:
           
            # 编译图时挂上 saver，图执行中的状态就能由 LangGraph 自动保存。
            graph = build_graph(saver, self.documents)
           
            # get_state 返回任务快照。values 非空表示已有业务状态，应加载该任务而不是覆盖它。
            if graph.get_state(config).values:
                raise ValueError("此任务已存在。")
            graph.invoke({"topic": topic, "mode": mode, "attachments": attachments,
                          "feature": feature, "action": action, "demo": demo}, config)

    def new_id(self) -> str:
        """uuid4 生成随机标识，hex 输出便于复制的无连字符格式。此操作只生成 ID。
        """
        return uuid4().hex

    def snapshot(self, task_id: str):
        """按任务 ID 读取最近保存的状态。
        返回
            数据库文件不存在时返回 None。文件存在时返回 StateSnapshot，
            其中未找到对应任务时 values 为空。
        """
        # 验证用户输入的任务 ID。
        config = _config(task_id)
        # 首次运行可能没有检查点文件。此时返回 None，可避免一次查询意外创建数据库。
        if not self.database.is_file():
            return None
        
        # 使用与启动相同的数据库和检查点配置。这里只读取保存的状态。
        with _TASK_LOCK, SqliteSaver.from_conn_string(str(self.database)) as saver:
            # 数据库存在但 ID 未命中时，LangGraph 会返回空状态，由界面检查 values。
            return build_graph(saver, self.documents).get_state(config)

    def resume(self, task_id: str, interrupt_id: str, decision: dict) -> None:
        """在进程锁内核对挂起的中断 ID，并用审批决定继续执行工作流。
        参数
            task_id：要恢复的任务 ID。
            interrupt_id：当前等待审批的中断标识。
            decision：用户批准、取消或编辑的内容。

        返回
            None。将决定提交至图，并持久化后续进度。
        """
       
        config = _config(task_id)
        with _TASK_LOCK, SqliteSaver.from_conn_string(str(self.database)) as saver:
            graph = build_graph(saver, self.documents)
            # 审批页面可能已打开一段时间，先从数据库读取最新的任务快照。
            snapshot = graph.get_state(config)
            # any 遍历当前尚未处理的中断。找不到该 ID 时提示用户刷新任务状态。
            if not any(item.id == interrupt_id for item in snapshot.interrupts):
                raise ValueError("审批已更新，请载入任务最新状态。")
            # LangGraph 会从暂停节点的开头重新执行，在 interrupt() 处返回传入的 decision。
            # 审批节点随后处理批准或取消，再由图的路由决定下一步。
            graph.invoke(Command(resume={interrupt_id: decision}), config)

    def retry(self, task_id: str) -> None:
        """当任务有待执行节点且没有挂起审批时，从最近的检查点继续执行。
            工作流运行到下一次中断或结束时返回 None。执行出错时向调用方抛出异常。
        """
        # 沿用原任务 ID，加载该任务最后一次已保存的进度。
        config = _config(task_id)
        with _TASK_LOCK, SqliteSaver.from_conn_string(str(self.database)) as saver:
            graph = build_graph(saver, self.documents)
            snapshot = graph.get_state(config)
            # next 记录仍待执行的节点。若存在审批中断，则应该通过 resume() 提交用户决定。
            if not snapshot.next or snapshot.interrupts:
                raise ValueError("此任务没有可重试的节点。")
            # None 表示本次不提供新的初始状态，执行从已有 checkpoint 的待处理节点继续。
            graph.invoke(None, config)

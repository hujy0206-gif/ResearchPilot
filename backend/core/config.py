"""从项目根目录读取本地配置。

模块职责
    读取项目配置和环境变量，向业务层提供数据库路径与当次模型连接参数。
"""

import os
from pathlib import Path
from backend.core import constants
from backend.core.project_paths import get_project_root

from dotenv import dotenv_values

MAX_WORKER = constants.SEARCH_MAX_WORKERS  # 并行检索时检索数
PROJECT_ROOT = get_project_root()

def load_config() -> Path:
    """加载通用环境变量并返回收藏文件路径，DeepSeek 配置独立读取。
    """
    # 通用配置保留进程中已有的值。DeepSeek 的密钥和模型有单独的读取优先级。
    for name, value in dotenv_values(PROJECT_ROOT / ".env").items():
        if value is not None and name not in {"DEEPSEEK_API_KEY", "DEEPSEEK_MODEL"}:
            os.environ.setdefault(name, value)
    return Path(os.getenv("RESEARCHPILOT_DB") or PROJECT_ROOT / "data" / "library.sqlite3")


def deepseek_settings() -> tuple[str, str]:

    """返回本次 DeepSeek 配置。项目文件中的非空值优先，空值回退到进程环境。
    返回密钥与模型名的二元组，缺少密钥时第一项为空字符串。
    """
    values = dotenv_values(PROJECT_ROOT / ".env")
    key = (values.get("DEEPSEEK_API_KEY") or "").strip() or os.getenv("DEEPSEEK_API_KEY", "").strip()
    model = (values.get("DEEPSEEK_MODEL") or "").strip() or os.getenv("DEEPSEEK_MODEL", "").strip()
    return key, model or constants.DEFAULT_DEEPSEEK_MODEL

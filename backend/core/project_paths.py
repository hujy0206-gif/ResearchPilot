"""定位 ResearchPilot 仓库根目录，供环境配置和本地数据目录解析使用。

模块职责
    导出 get_project_root，从脚本所在地向上查找 pyproject.toml。
"""

from pathlib import Path

def get_project_root() -> Path:
    """向上查找包含 pyproject.toml 的目录，作为项目根目录。

    参数
        无显式参数。

    返回
        包含 pyproject.toml 的父目录 Path；找不到时抛出 FileNotFoundError。
    """
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise FileNotFoundError("未找到 pyproject.toml，无法确定项目根目录")
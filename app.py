"""兼容从项目根目录启动的 Streamlit 工作台入口。

模块职责
    调用 frontend.app.main 组装页面。
"""

from frontend.app import main

if __name__ == "__main__":
    main()

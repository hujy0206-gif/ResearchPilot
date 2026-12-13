"""结构化输出模型配置。

模块职责
    为检索规划提供带约束的 DeepSeek 客户端，返回能解析 SearchPlan 的调用对象。
"""

from langchain_deepseek import ChatDeepSeek

from backend.core import constants
from backend.agent.search_plan import SearchPlan

def build_planner_model(api_key: str, model: str):
    """使用当次配置创建 DeepSeek 客户端，校验 JSON 并限制网络重试次数。
    参数
        api_key：当前请求使用的 DeepSeek 密钥。
        model：该请求的模型标识。
    返回
        绑定检索计划结构和调用预算的 LangChain Runnable。
    """
    return ChatDeepSeek(
        api_key=api_key,
        model=model,
        timeout=constants.PLANNER_TIMEOUT_SECONDS,
        max_retries=constants.PLANNER_MAX_RETRIES,
        max_tokens=constants.PLANNER_MAX_OUTPUT_TOKENS,
        extra_body={
            "thinking": {
                "type": "disabled"}
            },
    ).with_structured_output(SearchPlan, method="json_mode")
    # 把 ChatDeepSeek 包装成“结构化输出”Runnable：
    # - method="json_mode"：用 JSON mode 实现，即提示模型输出 JSON，
    # 再由 LangChain 按 SearchPlan 解析，校验模型生成的检索计划
    # 返回值不再是 ChatDeepSeek 实例，而是一个 Runnable（可 invoke/ainvoke），
    # 所以函数名 build_planner_model 返回的其实是“可调用的结构化模型链”。

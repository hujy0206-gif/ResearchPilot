"""将用户输入的研究主题转为可编辑的检索计划。
通过DeepSeek生成计划,并显示具体异常内容

模块职责
    通过模型或本地回退把自然语言主题转成检索词与年份范围。
"""

from datetime import date

from langchain_core.exceptions import ModelConnectionError, ModelTimeoutError, OutputParserException

from backend.core import constants
from backend.agent.search_plan import SearchPlan
from backend.core.config import deepseek_settings
from backend.core.llm import build_planner_model


def plan_search(topic: str) -> tuple[SearchPlan, str | None]:
    """通过 DeepSeek 生成计划。缺少密钥或调用失败时，保留原文供用户调整。
    将研究问题 topic转为简洁的英文检索词
    参数
        topic：用户输入的检索主题。
    返回
        检索计划及可选降级提示的二元组。
    """
    # 模型不可用时的可用证据或计划。
    fallback = SearchPlan(queries=[topic])
    api_key, model = deepseek_settings()

    if not api_key:
        return fallback, "未配置 DeepSeek API Key。请配置APIkey后继续检索。"

    try:
        # planner为本次调用的大模型客户端
        planner = build_planner_model(api_key, model)
        return planner.invoke([
            ("system", f"当前年份是 {date.today().year}。将研究问题转为 "
             f"{constants.SEARCH_MIN_QUERIES} 到 {constants.SEARCH_MAX_QUERIES} 个简洁的英文学术检索词。"
             '返回 JSON，例如 {"queries":["multimodal models"],"start_year":null,"end_year":null}。'
             "范围含首尾。近 N 年包含今年和前 N-1 年。只在提问包含时间要求时填年份。"),
            ("human", topic),
        ]), None

    except ModelTimeoutError:
        reason = "请求 DeepSeek 超时"
    except ModelConnectionError:
        reason = "连接 DeepSeek 失败，请检查网络后再试"
    except (OutputParserException, ValueError):
        reason = "DeepSeek 返回的检索计划格式无效"
    except Exception as exc:
        status = getattr(exc, "status_code", None)
        reason = {
            401: "DeepSeek API Key 认证失败（HTTP 401）",
            402: "DeepSeek 账户余额不足（HTTP 402）",
            403: "当前密钥没有请求权限（HTTP 403）",
            404: "DeepSeek 模型或接口不可用（HTTP 404）",
            429: "DeepSeek 请求频率超限（HTTP 429）",
        }.get(status, "DeepSeek 规划失败，请稍后重试")
    return fallback, f"{reason}。可手动编辑检索计划。"

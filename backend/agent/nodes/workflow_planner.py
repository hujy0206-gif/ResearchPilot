"""
LangGraph工作流规划器，为 LangGraph 任务选择路径（"search", "read", "compare"）中的一个。

模块职责
    输入研究目标、任务模式和材料数，返回可人工编辑和审批的研究计划。
"""

from datetime import date 
import json  
import re 
from typing import Literal 

from langchain_deepseek import ChatDeepSeek  
from pydantic import Field  

from backend.agent.search_plan import SearchPlan  
from backend.core import constants 
from backend.core.config import deepseek_settings 

TaskMode = Literal["search", "read", "compare"]  # 最终路径只有检索、精读、对照，auto 在规划时解析。

#中文字符->数字
_RECENT_CHINESE = dict(zip("一二三四五六七八九十", range(1, 11))) | {"两": 2}


class WorkflowPlan(SearchPlan):
    # 继承 queries、start_year 和 end_year，再提供工作流所需的路径、目标和子主题。
    """LangGraph 审批前后的研究计划。

    构造参数与字段
        继承 SearchPlan 的查询词和年份，mode 是检索、阅读或对照路线，objective 是目标，subtopics 是用于核查覆盖的子主题。

    构造结果
        WorkflowPlan 类型的实例。
    """

    mode: TaskMode  # 条件路由，根据这个字段决定后续节点。
    
    # 研究目标必须非空，并沿用工作台文本输入的长度上限。
    objective: str = Field(min_length=1, max_length=constants.SEARCH_TOPIC_MAX_CHARS)
    
    # 每份计划获得独立的空列表，子主题数量沿用检索词数量上限。
    subtopics: list[str] = Field(default_factory=list, max_length=constants.SEARCH_MAX_QUERIES)


def _fallback(topic: str, mode: str, attachment_count: int) -> WorkflowPlan:
    """无模型时通过用户选择、附件和关键词确定可审批的初始计划。

    参数
        topic：原始研究目标。
        mode：指定任务类型或 auto。
        attachment_count：可用附件数量。

    返回
        按关键词、附件和年份规则生成的 WorkflowPlan。
    """
    # 离线时只从当前请求提取检索词和年份，审批目标仍展示可用于理解指代的历史。
    objective = topic
    topic = topic.partition(constants.CHAT_CONTEXT_SEPARATOR)[0]
    # 只有 auto 需要推断。用户明确选择的路径直接沿用。
    if mode == "auto":
        # 对照优先于精读。附件达到对照门槛，或主题中出现比较意图，就走对照。
        if attachment_count >= constants.COMPARISON_MIN_PAPERS or re.search(r"比较|对比|对照|compare|versus", topic, re.I):
            mode = "compare"
        # 排除对照后，已有附件或出现阅读意图时走精读。re.I 让英文关键词忽略大小写。
        elif attachment_count or re.search(r"精读|解读|分析.*论文|analy[sz]e|read the paper", topic, re.I):
            mode = "read"
        else:
            mode = "search"  # 缺少对照或阅读信号时，先从学术检索开始。

    # 提取 1900–2099 年间的四位年份。前后的数字断言防止从更长编号中截取年份。
    dates = [int(value) for value in re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", topic)]
    
    # 识别「近 3 年」或「近三年」，第一个捕获组是数字部分。
    recent = re.search(r"近\s*(\d+|[一二两三四五六七八九十])\s*年", topic)
   
    # 主题同时出现具体年份和相对时间时，优先使用具体年份。
    if recent and not dates:
        raw = recent[1]  # 取捕获组，去掉「近」和「年」。
        # ASCII 数字用 int 转换，支持的中文数字从映射表取值。
        years = int(raw) if raw.isascii() else _RECENT_CHINESE[raw]
        # 最短包含当前年，最长从项目配置的最早年份算起。
        years = max(1, min(years, date.today().year - constants.SEARCH_MIN_YEAR + 1))
        # 年份范围两端都计入，所以近三年是当前年及前两年。
        dates = [date.today().year - years + 1, date.today().year]

    # 按中英文逗号、分号及换行拆分主题，去掉空白片段。
    parts = [p.strip() for p in re.split(r"[，,；;\n]+", topic) if p.strip()]
  
    # 保留原主题作为目标，分段为空时用原主题作为唯一检索词。
    # [2026-12-10 · 2026-12-10-1840-research-chat] 保留完整目标以供审批。
    # return WorkflowPlan(mode=mode, objective=topic,
    return WorkflowPlan(mode=mode, objective=objective,
                        queries=(parts or [topic])[:constants.SEARCH_MAX_QUERIES],
                        # 多个年份取最小和最大值。只有一个时只查该年，缺省为 None。
                        start_year=min(dates, default=None), end_year=max(dates, default=None))


def plan_workflow(topic: str, mode: str, attachment_count: int) -> tuple[WorkflowPlan, str | None]:
    """优先让 DeepSeek 拆分子主题和检索词，
    缺省调用_fallback生成

    参数
        topic：待拆解的研究目标。
        mode：用户指定路线或 auto。
        attachment_count：准备使用的 PDF 数量。

    返回
        WorkflowPlan 与可选提示。模型失败时使用本地计划。
    """
    key, model = deepseek_settings() 
    if key: 
        try:
            decision = ChatDeepSeek(model=model,
                                    api_key=key,
                                    timeout=constants.PLANNER_TIMEOUT_SECONDS,  # 单次请求的等待上限。
                                    max_retries=constants.PLANNER_MAX_RETRIES,  # SDK 对可重试错误的重试上限。
                                    max_tokens=constants.PLANNER_MAX_OUTPUT_TOKENS,  # 规划输出长度预算。
                                    extra_body={"thinking": {"type": "disabled"}})  # 请求非思考模式。

            # 使用 JSON 模式接收结果，由 WorkflowPlan 解析并校验字段。
            candidate = decision.with_structured_output(WorkflowPlan, method="json_mode").invoke([
                # 系统消息给出年份基准、查询数量上限、可选路径和 JSON 示例。
                ("system", f"当前年份 {date.today().year}。拆分用户的学术任务。"
                 f"生成最多 {constants.SEARCH_MAX_QUERIES} 个英文关键词查询及对应子主题。"
                 "若无日期限制则年份为 null。mode 在 search、read、compare 中选择。返回 JSON，结构例如 "
                 '{"mode":"compare","objective":"...","queries":["retrieval methods"],'
                 '"subtopics":["retrieval"],"start_year":null,"end_year":null}。'),

                # 用户消息只传任务主题、所选模式及附件数量，中文保留为原字符。
                ("human", json.dumps({"request": topic, "mode": mode, "attached_pdfs": attachment_count},
                                     ensure_ascii=False)),
            ])
            # 用户手动选择优先。只有 auto 会保留模型选择的路径。
            if mode != "auto":
                candidate.mode = mode
            return candidate, None
        except Exception:
            # 请求或结构化解析失败时，返回本地计划和统一提示，隐藏底层服务错误。
            return _fallback(topic, mode, attachment_count), "DeepSeek 规划不可用，已生成可编辑的本地计划。"
    # 缺少密钥时直接用本地规则，用户仍可在审批页编辑计划。
    return _fallback(topic, mode, attachment_count), "未配置 DeepSeek，使用可编辑的本地检索计划。"


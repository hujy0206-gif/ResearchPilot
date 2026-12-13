"""定义学术检索的输入契约。
    SearchPlan 描述发送给检索函数的一批查询及可选年份范围。
    任务模式、审批和子主题由工作流管理。
"""

# Pydantic 先检查字段的类型和边界，再运行整份计划的校验。
from pydantic import BaseModel, Field, model_validator

# 检索词及年份限制与界面共用同一份配置。
from backend.core import constants

class SearchPlan(BaseModel):
    """经 Pydantic 校验的查询词和闭区间年份。
        queries 是可发送给数据源的查询词
        start_year 与 end_year 是可选的闭区间边界。
    """

    # Field 先检查输入列表长度。即使多余项都是重复查询，超出上限也会在去重前被拒绝。
    queries: list[str] = Field(min_length=constants.SEARCH_MIN_QUERIES, max_length=constants.SEARCH_MAX_QUERIES)

    # 起始年份可省略，省略时由数据源按无下界处理。
    start_year: int | None = Field(default=None, ge=constants.SEARCH_MIN_YEAR, le=constants.SEARCH_MAX_YEAR)

    # 结束年份可省略，填写时包含该年。
    end_year: int | None = Field(default=None, ge=constants.SEARCH_MIN_YEAR, le=constants.SEARCH_MAX_YEAR)

    # mode="after"：在所有字段级校验（类型、Field 约束）都通过之后运行。
    @model_validator(mode="after")
    def validate_plan(self):
        """清理并去重检索词，同时拒绝倒置的年份区间。
        返回清理后的当前实例。若没有有效查询，或起始年份晚于结束年份，校验失败。
        """
        
        # 去掉首尾空白、丢弃空项、按字符上限截断，再按完整字符串去重。大小写不同的查询分别保留。
        self.queries = list(dict.fromkeys(q.strip()[:constants.SEARCH_QUERY_MAX_CHARS]
                                         for q in self.queries if q.strip()))
       
        # 字段级校验允许只含空格的字符串，清理后需要再次确认至少有一条有效查询。
        if not self.queries:
            # 将错误反馈给审批表单，避免启动无查询词的检索。
            raise ValueError("检索词不能为空")
       
        # 只有在上下界都给出时才判断闭区间的先后顺序。
        if self.start_year and self.end_year and self.start_year > self.end_year:
            # 防止把倒置的范围原样交给各论文 API。
            raise ValueError("起始年份晚于结束年份")
        # Pydantic 的模型级校验返回已规整的当前实例。
        return self


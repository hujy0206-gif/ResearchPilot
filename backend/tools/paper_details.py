"""规范化不同数据源共享的论文链接和 DOI
"""

import re
from urllib.parse import urlsplit
# 导入 urlsplit，把 URL 拆成 scheme、netloc、path 等部分，便于校验协议、主机和用户信息。

def http_url(value: str | None) -> str | None:
    """仅保留可以安全展示为外部网页的 HTTP(S) 链接。

    参数
        value：可能来自外部论文记录的链接。

    返回
        可以展示的 HTTP(S) URL，无效或不受支持时为 None。
    """
    if value:
        try:
            parts = urlsplit(value)
            if parts.scheme in {"https", "http"} and parts.hostname and not parts.username:
                return value
        except ValueError:
            pass
    return None


def normalize_doi(value: str | None) -> str | None:
    """将 DOI URL、带前缀的 DOI 和裸 DOI 归一到相同的键。

    参数
        value：裸 DOI、带前缀的标识或 DOI URL。

    返回
        统一大小写和表示形式的 DOI，缺值时为 None。
    """
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "", value.strip().casefold()) if value else None

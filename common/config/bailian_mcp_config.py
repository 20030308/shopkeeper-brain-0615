# 导入核心依赖：数据类、环境变量读取、路径处理
from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


# 定义mcp的服务配置
@dataclass
class McpConfig:
    mcp_base_url: str
    api_key : str
    enable: bool  # 是否启用联网搜索（WEB_SEARCH_ENABLE）；关闭时节点直接跳过，不发起网络请求

mcp_config = McpConfig(
    mcp_base_url=os.getenv("MCP_DASHSCOPE_BASE_URL"),
    api_key=os.getenv("OPENAI_API_KEY"),
    enable=os.getenv("WEB_SEARCH_ENABLE", "True").lower() == "true"
)

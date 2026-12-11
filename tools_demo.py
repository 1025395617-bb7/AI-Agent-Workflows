import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

# 1. 初始化模型
llm = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    model="deepseek-chat",
    temperature=0
)

# 2. 写两个工具（用 @tool 装饰器，告诉大模型这是它能用的“法宝”）
@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气情况。参数 city 必须是城市名称，比如'深圳'或'北京'。"""
    # 这里咱们只是模拟，真正开发时会去调高德或天气API
    if "深圳" in city:
        return "深圳今天是晴天，气温 22 度，非常适合出去跑业务。"
    return f"{city}今天多云，气温 15 度。"

@tool
def calculate_age(birth_year: int) -> int:
    """根据出生年份计算今年几岁。参数 birth_year 必须是整数，比如 1995。"""
    return 2024 - birth_year

# 把工具打包进一个列表里
tools = [get_weather, calculate_age]

# 3. 创建提示词模板
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个乐于助人的 AI 助手。你可以使用提供的工具来回答问题。"),
    ("human", "{input}"),
    ("placeholder", "{agent_scratchpad}"), # 这是个固定写法，给工具执行过程留个空位
])

# 4. 把模型、工具、提示词组装成一个 Agent（智能体）
# 5. 创建执行器（真正负责跑起来的引擎）
agent = create_agent(model=llm, tools=tools, system_prompt="你是一个乐于助人的 AI 助手。你可以使用提供的工具来回答问题。")

# 6. 开始测试！
print("=== 测试 1：问天气 ===")
response1 = agent.invoke({"messages": "深圳今天天气怎么样？"})#调用上面创建的agent
print("最终回答:", response1["messages"][-1].content)#-1表示倒数第一个，[messages][-1].content指把messages的最后一页的内容抽出来

print("\n=== 测试 2：让它算数 ===")
response2 = agent.invoke({"messages": "我是1995年出生的，今年多大了？"})
print("最终回答:", response2["messages"][-1].content)
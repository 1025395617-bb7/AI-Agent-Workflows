import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.chat_history import BaseChatMessageHistory,InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# 1. 加载密钥
load_dotenv()

# 2. 初始化大模型
llm = ChatOpenAI(#ChatOpenAI为遥控器 下面的url为选台
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    model="deepseek-chat",
    temperature=0.7
)

# 3. 建立提示词模板（核心：把不变的规则和变的商品名分开）
prompt = ChatPromptTemplate.from_messages([
    ("system", "你是一个极其资深的跨境电商运营专家，擅长写出吸引人的英文商品短文案。"),
    ("user", "请帮我的商品写一条英文的 Twitter 宣传语。商品名是：{product_name}")
])

# 4. 把模板和大模型连接起来，形成一个“链条” (Chain)
# 这就是 LangChain 里最经典的魔法符号：管道符 `|`
chain = prompt | llm

# 5. 塞入真实商品名，触发链条
print("正在生成中...")
result = chain.invoke({"product_name": "便携式榨汁机"})

# 6. 打印最终结果
print("\n--- 生成结果 ---")
print(result.content)
# ... 前面加载模型和 prompt 的代码保持不变 ...

# 准备一个地方存聊天记录（这里存在内存里）
store = {}#空字典

def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in store:#session_id:用户的“专属会员号”用于隔离用户，防止互相看到聊天记录
        store[session_id] = InMemoryChatMessageHistory()#专属会员的记事本
    return store[session_id]

# 注意！要想让记忆生效，Prompt 里必须插一个变量占位符：{history}
prompt_with_history = ChatPromptTemplate.from_messages([
    ("system", "你是一个极其资深的跨境电商运营专家。"),
    ("placeholder", "{history}"), # <--- 关键：让 AI 把之前的聊天记录插在这里
    ("user", "{input}")
])

chain = prompt_with_history | llm#将提示词prompt与llm连接起来

# 把 AI 包装成一个“带有记忆的对话框”
with_message_history = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)

# 第一次对话
print("--- 第一轮 ---")
res1 = with_message_history.invoke(#调用历史记录
    {"input": "我想买一台便携式榨汁机，有什么推荐？"},
    config={"configurable": {"session_id": "user_001"}} # 给它一个记忆的 ID
)
print(res1.content)

# 第二次对话（故意不提榨汁机，看它能不能记住）
print("\n--- 第二轮 ---")
res2 = with_message_history.invoke(
    {"input": "它的电池续航大概多久？"},
    config={"configurable": {"session_id": "user_001"}} # 用同一个 ID
)
print(res2.content)
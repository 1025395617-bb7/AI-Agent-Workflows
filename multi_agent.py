import os
from typing import TypedDict, Literal#TypedDict有格式的字典 dict指字典
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

load_dotenv()

# 1. 初始化大模型（这次用温度0，让它的判断更严谨）
llm = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    model="deepseek-chat",
    temperature=0
)


# 2. 定义“状态（State）” —— 相当于一个全公司共享的飞书文档
class AgentState(TypedDict):#使用TypedDict工具来将AgentState定义为表单，里面分为messages和next_agent两栏
    messages: list  # 用户的聊天记录 messages栏只能装列表list
    next_agent: str  # 下一步该哪个专家接手 next_agent栏只能装字符串


# 3. 定义“主管”节点（Router）
def supervisor_node(state: AgentState):
    print("\n--- 👨‍💼 主管正在看用户的问题... ---")
    # 让大模型根据用户的话进行分类
    prompt = f"""
    你是一个电商公司的客服主管。请判断用户的问题属于哪个部门。
    如果用户问的是商品、尺码、材质、推荐，请回复：product_expert
    如果用户问的是退货、退款、物流、发货，请回复：refund_expert
    如果都不是，请回复：general_expert
    用户的问题是：{state['messages'][-1].content}
    只需要回复部门的英文代号，不要加任何标点符号。
    """#state['messages']:打开上面定义的AgentState找到messages这个列表，这个列表里记录了所有的聊天记录，[-1].content表示取最后一条记录

    response = llm.invoke(prompt)
    category = response.content.strip()#category：类，在这指下一个受理的专员，提取出大模型给的回复并用.strip进行清洗

    print(f"--- 主管决定：把单子转给 [{category}] ---")
    # 把决定写进共享文档
    return {"next_agent": category}


# 4. 定义“售后专员”节点
def refund_expert_node(state: AgentState):
    print("\n--- 💰 售后专员正在处理... ---")
    prompt = f"你是一个耐心的售后专员。请回答用户的问题，并告诉用户7天无理由退换。用户说：{state['messages'][-1].content}"
    response = llm.invoke(prompt)
    return {"messages": [response]}


# 5. 定义“导购专员”节点
def product_expert_node(state: AgentState):
    print("\n--- 🛍️ 导购专员正在处理... ---")
    prompt = f"你是一个热情的导购专员。请根据用户的问题推荐商品。用户说：{state['messages'][-1].content}"
    response = llm.invoke(prompt)
    return {"messages": [response]}


# 6. 定义“兜底专员”节点（防止主管遇到不会的问题）
def general_expert_node(state: AgentState):
    print("\n--- 🎧 万能客服正在处理... ---")
    prompt = f"你是一个友好的客服。请回答用户的问题：{state['messages'][-1].content}"
    response = llm.invoke(prompt)
    return {"messages": [response]}


# ================= 开始画图（LangGraph 的核心） =================
# 建立一张新的工作流图
workflow = StateGraph(AgentState)

# 把刚才写的员工（节点）加进图里 node：节点
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("refund_expert", refund_expert_node)
workflow.add_node("product_expert", product_expert_node)
workflow.add_node("general_expert", general_expert_node)

# 设定起点：一开始必须先找主管
workflow.set_entry_point("supervisor")

# 设定主管的“分流路线”（条件边）edge：边
workflow.add_conditional_edges(
    "supervisor",
    lambda x: x["next_agent"],  # 根据主管返回的 next_agent 决定去哪 lambda x：定义x
    {
        "refund_expert": "refund_expert",
        "product_expert": "product_expert",
        "general_expert": "general_expert"
    }
)

# 设定专家的终点：专家回答完，直接结束
workflow.add_edge("refund_expert", END)
workflow.add_edge("product_expert", END)
workflow.add_edge("general_expert", END)

# 编译成可运行的机器
app = workflow.compile()

# ================= 开始测试 =================
if __name__ == "__main__":
    print("\n🤖 智能客服系统已上线（输入 quit 退出）")

    # 测试 1：问商品
    print("\n【用户】：我想买一件防晒服，有什么推荐吗？")
    res1 = app.invoke({"messages": [HumanMessage(content="我想买一件防晒服，有什么推荐吗？")]})
    print(f"✅ 最终回复：{res1['messages'][-1].content}")

    # 测试 2：问售后
    print("\n【用户】：我买的衣服尺码不对，怎么退货？")
    res2 = app.invoke({"messages": [HumanMessage(content="我买的衣服尺码不对，怎么退货？")]})
    print(f"✅ 最终回复：{res2['messages'][-1].content}")
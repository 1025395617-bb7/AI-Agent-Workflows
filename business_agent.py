import os
from typing import TypedDict
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from langgraph.graph import StateGraph, END

load_dotenv()

# 1. 初始化大模型
llm = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com/v1",
    model="deepseek-chat",
    temperature=0.7
)


# 2. 定义“共享白板”（State）
# 这次的 State 更复杂，要记录每个环节的产出
class BusinessState(TypedDict):
    product_name: str  # 用户输入的商品名
    selling_points: str  # 选品专家分析的卖点
    listing: str  # 文案专家写的Listing
    pricing: str  # 定价专家的建议


# 3. 定义节点 A：选品专家
def product_analyst_node(state: BusinessState):
    print("\n--- 🕵️‍♂️ 选品专家正在提取卖点... ---")
    prompt = f"你是一个资深的跨境电商选品专家。请分析商品【{state['product_name']}】，列出3个核心英文卖点。只要卖点，不要废话。"
    response = llm.invoke(prompt)
    # 把结果写回白板的 selling_points 栏
    return {"selling_points": response.content}#.content表示取response里的关键内容


# 4. 定义节点 B：文案专家
def copywriter_node(state: BusinessState):
    print("\n--- ✍️ 文案专家正在根据卖点写 Listing... ---")
    # 注意这里：文案专家会去白板上拿选品专家刚才写的 selling_points
    prompt = f"你是一个顶级的电商文案专家。请根据以下卖点，为商品写一段极具吸引力的英文 Listing（包含标题和五行要点）：\n{state['selling_points']}"
    response = llm.invoke(prompt)
    return {"listing": response.content}


# 5. 定义节点 C：定价专家
def pricing_expert_node(state: BusinessState):
    print("\n--- 💰 定价专家正在计算利润空间... ---")
    # 定价专家会参考前两位同事的成果
    prompt = f"你是一个电商定价专家。商品名：{state['product_name']}。卖点：{state['selling_points']}。Listing：{state['listing']}。\n请基于上述信息，给出一个合理的亚马逊美元（USD）定价建议，并说明理由。"
    response = llm.invoke(prompt)
    return {"pricing": response.content}


# ================= 开始画图编排 =================
workflow = StateGraph(BusinessState)

# 把三个专家加进去
workflow.add_node("analyst", product_analyst_node)
workflow.add_node("copywriter", copywriter_node)
workflow.add_node("pricer", pricing_expert_node)

# 设定起点：必须先找选品专家
workflow.set_entry_point("analyst")

# 设定流水线（这里用的是普通边，表示按顺序执行，没有分支）
# 就像流水线传送带：A做完了给B，B做完了给C，C做完了下班。
workflow.add_edge("analyst", "copywriter")
workflow.add_edge("copywriter", "pricer")
workflow.add_edge("pricer", END)

# 编译机器
app = workflow.compile()

# ================= 开始测试 =================
if __name__ == "__main__":
    print("🚀 跨境电商全自动营销工作流启动！")
    user_input = "便携式户外露营风扇"
    print(f"【老板需求】：帮我把这个产品搞定：{user_input}")

    # 运行图表，初始状态只传入商品名
    final_state = app.invoke({"product_name": user_input})

    # 打印最终白板上的所有数据
    print("\n================= 最终报表 =================")
    print(f"【商品名称】：{final_state['product_name']}")
    print(f"\n【核心卖点】：\n{final_state['selling_points']}")
    print(f"\n【英文 Listing】：\n{final_state['listing']}")
    print(f"\n【定价建议】：\n{final_state['pricing']}")
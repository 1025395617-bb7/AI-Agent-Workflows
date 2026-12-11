# 🤖 AI-Agent-Workflows

基于 LangChain 与 LangGraph 框架构建的跨境电商多 Agent 协作系统。

## 📖 项目简介
本项目旨在探索大语言模型（LLM）在复杂业务场景下的自动化落地。通过引入多智能体（Multi-Agent）架构与状态驱动（State-driven）编排，将复杂的电商营销任务拆解为选品、文案、定价等独立节点，实现全自动流水线作业。

## 🛠️ 技术栈
- **核心框架**：LangChain, LangGraph
- **大语言模型**：DeepSeek API (兼容 OpenAI SDK)
- **数据校验**：Pydantic, TypedDict
- **环境管理**：python-dotenv, pip

## 🚀 核心功能
1. **Tools 工具调用** (`tools_demo.py`)：让大模型具备调用外部 Python 函数（如计算、查询）的能力。
2. **多 Agent 路由分发** (`multi_agent.py`)：基于主管（Supervisor）节点，精准识别用户意图并分发给售后、导购等专家 Agent。
3. **自动化流水线** (`business_agent.py`)：利用 DAG（有向无环图）编排“选品分析 -> Listing生成 -> 定价建议”的长链路任务，实现结构化数据的无缝传递。

## ⚙️ 本地运行指南
1. 克隆本项目并进入虚拟环境。
2. 安装依赖：`pip install -r requirements.txt`
3. 在根目录创建 `.env` 文件，并配置：`DEEPSEEK_API_KEY=你的密钥`
4. 运行各模块：`python business_agent.py`
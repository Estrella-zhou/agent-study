# agent-study — 从零手写 LLM Agent 全链路

不依赖任何 Agent 框架，用 OpenAI 兼容接口（通义 qwen-plus）从裸 API 调用开始，
逐步搭建出带工具、带知识、带记忆、带错误处理的完整 Agent，
从而真正理解 LangGraph 等框架底层替你做了什么。

## 项目脉络

11 月：从裸 API 调用起步，逐步加上工具调用、RAG 知识库、ReAct 循环、记忆，完成一个最小可用 Agent。
12 月：手写《Building Effective Agents》的五个 Workflow 编排模式（不依赖 LangGraph），理解多步骤任务的组织方式。目前已完成模式 1~4，模式 5（评估器-优化器）进行中。

### 基础链路（11月）

| 文件 | 内容 | 关键点 |
|---|---|---|
| chat.py | 多轮对话机器人 | messages 历史、LLM 无状态 |
| tool01.py | 双工具调用闭环 | tools JSON Schema、tool_calls/tool 角色 |
| tools_demo.py | 工具调用封装版 | ask_with_tools(question, max_rounds) |
| chunk.py | 文档切块 | 按字数+overlap / 按段落两种切法 |
| retrieve.py | 向量检索 | text-embedding-v3、余弦相似度（纯Python实现） |
| rag_chat.py | RAG 聊天机器人 | 启动时嵌入知识库、相似度阈值过滤 |
| rag_compare.py | RAG 对照实验 | 有/无知识库对比、token 经济学 |
| react.py | 手写 ReAct 循环 | 想→做→看、json 持久化记忆、错误重试、计时日志 |
| agent.py | 工程化封装 | run_agent(question)、verbose 开关、记忆注入 |

### Workflow 编排模式（12月，手写《Building Effective Agents》）

| 文件 | 模式 | 关键点 |
|---|---|---|
| chain.py | 1. Prompt Chaining 提示链 | 固定串联（大纲→正文），中间加程序化检查门，失败可拦截 |
| router.py | 2. Routing 路由 | LLM 先分类，再分派到对应处理器；5 题分类全中 |
| parallel.py | 3. Parallelization 并行化 | 同问题多路并行生成 + 投票；一答一审双视角 |
| parallel_compare.py | 并行对照实验 | 串行 vs 并行多路，实测加速比 2.4~2.7×（接近理论 3× 上限） |
| orchestrator.py | 4. Orchestrator-Workers 协调器-工作者 | 主 LLM 动态拆任务→并行派发 worker→汇总；跨领域问题也能自适应拆解 |

## 运行方式

```bash
pip install openai
# 把你的 DashScope API key 放进同目录 key.txt（已被 .gitignore 排除，不会入库）
python agent.py
```

## 环境说明

- Python 3.12 + openai SDK
- 模型：qwen-plus（对话/工具调用）、text-embedding-v3（1024维向量）
- API key 存于本地 key.txt，任何密钥与运行产物（历史记录 json）均不入库
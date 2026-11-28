# agent-study — 从零手写 LLM Agent 全链路

不依赖任何 Agent 框架，用 OpenAI 兼容接口（通义 qwen-plus）从裸 API 调用开始，
逐步搭建出带工具、带知识、带记忆、带错误处理的完整 Agent，
从而真正理解 LangGraph 等框架底层替你做了什么。

## 项目脉络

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
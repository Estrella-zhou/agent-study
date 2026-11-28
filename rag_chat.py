# rag_chat.py — RAG 聊天机器人：11/8 chat.py + 11/21 retrieve.py 合体
# 每轮先检索知识库，把最相关片段塞进 system，再回答

from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ===== 知识库 =====
KNOWLEDGE = [
    "力争2030年前实现碳达峰、2060年前实现碳中和，是中国向世界作出的庄严承诺。要积极稳妥推进碳达峰碳中和，立足我国能源资源禀赋，坚持先立后破，有计划分步骤实施碳达峰行动。",
    "全过程人民民主是社会主义民主政治的本质属性，实现了过程民主和成果民主、程序民主和实质民主、直接民主和间接民主、人民民主和国家意志相统一，是最广泛、最真实、最管用的民主。",
    "全面建成社会主义现代化强国，总的战略安排是分两步走：从二〇二〇年到二〇三五年基本实现社会主义现代化；从二〇三五年到本世纪中叶把我国建成富强民主文明和谐美丽的社会主义现代化强国。",
]

def embed(texts):
    """文字 → 向量"""
    resp = client.embeddings.create(model="text-embedding-v3", input=texts)
    return [item.embedding for item in resp.data]

def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(x * x for x in b) ** 0.5
    return dot / (na * nb)

# ===== 启动时把知识库向量算好，存起来（关键优化：只算一次）=====
print("正在构建知识库索引...")
KB_VECTORS = embed(KNOWLEDGE)
print("知识库就绪\n")

def retrieve(question, top_k=1):
    """检索：问题向量和每个片段算相似度，返回最相关的片段"""
    q_vec = embed([question])[0]
    scored = [(i, cosine(q_vec, v)) for i, v in enumerate(KB_VECTORS)]
    scored.sort(key=lambda x: x[1], reverse=True)
    results = []
    for idx, score in scored[:top_k]:
        print(f"  [检索] 命中片段{idx + 1}，相似度 {score:.4f}")
        results.append(KNOWLEDGE[idx])
    return results

# ===== 主循环：多轮对话 =====
print("=== RAG 聊天机器人（输入 exit 退出）===")

while True:
    user_input = input("你：").strip()
    if not user_input:
        continue
    if user_input.lower() == "exit":
        print("再见！")
        break

    # 1. 先检索
    chunks = retrieve(user_input)

    # 2. 拼上下文（硬约束防幻觉，11/20 验证过的结论）
    context = "\n".join(chunks)
    system = f"请只根据以下资料回答问题。资料中若没有相关信息，请直接回答'资料中未提及'。\n{context}"

    # 3. 带着资料提问（messages 每轮重建：system 是最新的检索结果，
    #    history 保留多轮对话记忆）
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_input},
    ]
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=messages,
        temperature=0,
    )
    reply = resp.choices[0].message.content
    print(f"AI：{reply}")
    print(f"（本轮 token：输入 {resp.usage.prompt_tokens}，输出 {resp.usage.completion_tokens}）\n")
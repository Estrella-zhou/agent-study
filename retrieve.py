# retrieve.py — 向量检索：把文字变成向量，按语义相似度找最相关片段
# 这是 RAG 第②步"检索"的真正实现（替代昨天的关键词匹配）

from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ===== 知识库（沿用昨天的三个片段）=====
KNOWLEDGE = [
    "力争2030年前实现碳达峰、2060年前实现碳中和，是中国向世界作出的庄严承诺。要积极稳妥推进碳达峰碳中和，立足我国能源资源禀赋，坚持先立后破，有计划分步骤实施碳达峰行动。",
    "全过程人民民主是社会主义民主政治的本质属性，实现了过程民主和成果民主、程序民主和实质民主、直接民主和间接民主、人民民主和国家意志相统一，是最广泛、最真实、最管用的民主。",
    "全面建成社会主义现代化强国，总的战略安排是分两步走：从二〇二〇年到二〇三五年基本实现社会主义现代化；从二〇三五年到本世纪中叶把我国建成富强民主文明和谐美丽的社会主义现代化强国。",
]

def embed(texts):
    """把一批文字变成向量列表"""
    resp = client.embeddings.create(
        model="text-embedding-v3",
        input=texts,
    )
    return [item.embedding for item in resp.data]

def cosine(a, b):
    """余弦相似度：两个向量的方向有多接近，越接近 1 越相似"""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return dot / (norm_a * norm_b)

def retrieve(question, top_k=2):
    """向量检索：问题 vs 每个片段算相似度，返回最相关的 top_k 个"""
    vectors = embed(KNOWLEDGE + [question])   # 片段和问题一起算
    q_vec = vectors[-1]                        # 最后一个是问题的向量
    scores = []
    for i, chunk_vec in enumerate(vectors[:-1]):
        scores.append((i, cosine(q_vec, chunk_vec)))
    scores.sort(key=lambda x: x[1], reverse=True)   # 按分数从高到低
    return scores[:top_k]

if __name__ == "__main__":
    # 第一步：看每个片段的向量长什么样
    v = embed(["测试"])
    print(f"向量维度：{len(v[0])}")           # 应该是 1024
    print(f"前5个数字：{v[0][:5]}")           # 一串 0.0x 左右的小数

    # 第二步：语义检索测试
    tests = [
        "温室气体排放什么时候到顶？",    # 关键词检索抓不到，向量检索应该命中片段1
        "选举和投票的制度是什么样的？",  # 应该命中片段2（民主）
        "国家发展分哪几个阶段？",        # 应该命中片段3（两步走）
    ]
    for q in tests:
        print(f"\n问：{q}")
        for idx, score in retrieve(q):
            print(f"  命中片段{idx + 1}  相似度 {score:.4f}  | {KNOWLEDGE[idx][:30]}...")
# rag_compare.py — 同一问题问两次：挂知识库 vs 不挂
# 模拟 RAG 的核心步骤：检索到的片段塞进 system，对比答案差异

from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ===== 模拟知识库：几段"文档片段"（来自《中国式现代化学习资料》）=====
KNOWLEDGE = [
    """[片段1] 力争2030年前实现碳达峰、2060年前实现碳中和，是中国向世界作出的庄严承诺。
    要积极稳妥推进碳达峰碳中和，立足我国能源资源禀赋，坚持先立后破，
    有计划分步骤实施碳达峰行动，深入推进能源革命，加快规划建设新型能源体系。""",

    """[片段2] 全过程人民民主是社会主义民主政治的本质属性，实现了过程民主和成果民主、
    程序民主和实质民主、直接民主和间接民主、人民民主和国家意志相统一，
    是最广泛、最真实、最管用的民主。""",

    """[片段3] 全面建成社会主义现代化强国，总的战略安排是分两步走：
    从二〇二〇年到二〇三五年基本实现社会主义现代化；
    从二〇三五年到本世纪中叶把我国建成富强民主文明和谐美丽的社会主义现代化强国。""",
]

# ===== 极简检索：按关键词重叠数挑最相关的片段（真实 RAG 用向量，这里用字面重叠模拟）=====
def retrieve(question, top_k=1):
    def score(chunk):
        return sum(1 for w in ["碳达峰", "碳中和", "两步走", "民主"] if w in chunk and w in question)
    ranked = sorted(KNOWLEDGE, key=score, reverse=True)
    return ranked[:top_k]

def ask(question, use_kb):
    if use_kb:
        context = "\n".join(retrieve(question))
        system = f"请只根据以下资料回答问题。资料中若没有相关信息，请直接回答'资料中未提及'。\n{context}"
        label = "【挂知识库】"
    else:
        system = "你是一个乐于助人的AI助手。"
        label = "【不挂知识库】"

    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ],
        temperature=0,   # 固定温度，排除随机性干扰，公平对比
    )
    print(f"\n===== {label} =====")
    print(resp.choices[0].message.content)
    u = resp.usage
    print(f"（输入 {u.prompt_tokens} + 输出 {u.completion_tokens} = 总 {u.total_tokens}）")
    return resp.choices[0].message.content

if __name__ == "__main__":
    q1 = "双碳目标的具体内容和时间节点是什么？"
    q2 = "牛顿第三定律的内容是什么？"

    print("问题1：", q1)
    ask(q1, use_kb=False)
    ask(q1, use_kb=True)

    print("\n" + "=" * 50)
    print("问题2（资料里没有的）：", q2)
    ask(q2, use_kb=False)
    ask(q2, use_kb=True)
# router.py — Workflow2 路由（Routing）：LLM 分类器 → 分派专用处理器
# 核心：模型只负责"判断标签"，跳转逻辑是代码 if/elif 写死的
import json
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

# ---------- 三个专用处理器（每个都只擅长一类事） ----------
def handle_stock(question):
    """股票查询处理器：硬编码三只股票的行情，答不上来就直说"""
    stocks = {"600519": "贵州茅台 1688.50 元", "300750": "宁德时代 215.40 元",
              "002594": "比亚迪 268.90 元"}
    for code, info in stocks.items():
        if code in question or any(name in question for name in info.split()[:2]):
            return f"【股票专员】{info}"
    return "【股票专员】抱歉，目前只收录了贵州茅台、宁德时代、比亚迪三只股票"

def handle_math(question):
    """数学计算处理器：把问题里的数字和运算符抽出来直接算"""
    import re
    nums = re.findall(r"-?\d+\.?\d*", question)
    if not nums:
        return "【数学专员】没找到数字，请换个问题"
    # 简化处理：找第一个运算符做一次运算
    op_map = {"加": "+", "减": "-", "乘": "*", "除": "/",
              "+": "+", "-": "-", "*": "*", "×": "*", "÷": "/"}
    for kw, op in op_map.items():
        if kw in question:
            a, b = float(nums[0]), float(nums[1]) if len(nums) > 1 else 0
            result = {"+": a+b, "-": a-b, "*": a*b}.get(op, a/b if b else "除零错误")
            return f"【数学专员】{a} {op} {b} = {result}"
    return f"【数学专员】抽出了数字 {nums}，但没找到运算符"

def handle_chat(question):
    """闲聊处理器：调 LLM 直接答（这是唯一还用到模型的分支）"""
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "system", "content": "你是一个友好的闲聊助手，回答简洁口语化。"},
                  {"role": "user", "content": question}])
    return f"【闲聊专员】{resp.choices[0].message.content}"

# ---------- 核心：路由分类器（LLM 只干这一件事：打标签） ----------
ROUTE_LABELS = {
    "stock": "涉及股票、股价、基金、行情等金融查询",
    "math": "涉及数字计算、加减乘除、数学运算",
    "chat": "闲聊、问候、常识问答、其他不涉及金融和数学的问题",
}

def classify(question):
    """让 LLM 只输出一个标签（stock / math / chat），不执行任何动作"""
    labels_desc = "\n".join(f"- {k}：{v}" for k, v in ROUTE_LABELS.items())
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "system",
                   "content": f"你是一个问题分类器。根据用户的问题，从以下标签中选一个最匹配的，只输出标签名（stock/math/chat），不要解释。\n{labels_desc}"},
                  {"role": "user", "content": question}])
    label = resp.choices[0].message.content.strip().lower()
    # 容错：模型可能夹带解释，只取第一个匹配的标签
    for valid in ROUTE_LABELS:
        if valid in label:
            return valid
    return "chat"  # 兜底归为闲聊

# ---------- 路由主逻辑 ----------
HANDLERS = {"stock": handle_stock, "math": handle_math, "chat": handle_chat}

def route(question):
    label = classify(question)
    print(f"  [路由] 分类结果：{label} → 分派给 {HANDLERS[label].__name__}")
    return HANDLERS[label](question)

if __name__ == "__main__":
    # 验收：每类 1 个问题，看路由是否正确分派
    tests = [
        "茅台现在多少钱一股？",          # 预期 → stock
        "238 加 47 等于多少？",          # 预期 → math
        "你今天过得怎么样？",             # 预期 → chat
        "宁德时代和比亚迪的股价对比",    # 预期 → stock
        "34 乘以 27",                    # 预期 → math
    ]
    for q in tests:
        print(f"\n问题：{q}")
        ans = route(q)
        print(f"回答：{ans}")
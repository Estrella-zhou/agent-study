# react.py — ReAct 循环 + json 记忆 + 错误重试 + 计时日志
import json
import time
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

HISTORY_FILE = "react_history.json"
MAX_RETRIES = 3          # ← 新增：任何失败最多重试 3 次

TOOLS = [
    {"type": "function", "function": {
        "name": "get_stock",
        "description": "查询股票实时行情，输入股票代码（如 600519、000001），返回名称、价格、涨跌幅",
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "股票代码，6位数字"}},
            "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "calculator",
        "description": "执行精确的加减乘除运算。任何数值计算都必须调用此工具，不要自己心算。",
        "parameters": {"type": "object", "properties": {
            "a": {"type": "number", "description": "第一个数"},
            "b": {"type": "number", "description": "第二个数"},
            "op": {"type": "string", "description": "运算符，+ - * /"}},
            "required": ["a", "b", "op"]}}},
]

def get_stock(code):
    return {"600519": "贵州茅台 1688.50 元", "300750": "宁德时代 215.40 元",
            "002594": "比亚迪 268.90 元"}.get(code, f"{code} 暂无数据")

def calculator(a, b, op):
    return {"+": a + b, "-": a - b, "*": a * b}.get(op, "除法不支持" if b == 0 else a / b)

AVAILABLE = {"get_stock": get_stock, "calculator": calculator}

# ---------- 记忆读写（昨天已有，未改动） ----------
def load_history():
    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except FileNotFoundError:
        return []

def save_history(history, question, answer):
    history.append({"time": time.strftime("%m-%d %H:%M"),
                    "question": question, "answer": answer})
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)

def build_system(history):
    base = ("你是一个严谨的助手。每次调用工具前，必须先用一两句话在content里写出你的思考"
            "（格式：思考：...），说明你接下来要做什么、为什么。")
    if not history:
        return base
    lines = "\n".join(
        f"[{h['time']}] 问：{h['question']} → 答：{h['answer']}"
        for h in history[-5:])
    return base + "\n\n以下是历史对话记忆（供你参考）：\n" + lines

# ---------- 新增 1：带重试 + 计时的 LLM 调用 ----------
def call_llm(messages):
    """网络错误时自动重试，最多 MAX_RETRIES 次；每次记录耗时"""
    for attempt in range(1, MAX_RETRIES + 1):
        start = time.time()
        try:
            resp = client.chat.completions.create(
                model="qwen-plus", messages=messages, tools=TOOLS, tool_choice="auto")
            elapsed = time.time() - start
            print(f"  （日志：API 调用成功，第 {attempt} 次尝试，耗时 {elapsed:.2f}s）")
            return resp
        except Exception as e:
            elapsed = time.time() - start
            print(f"  （日志：第 {attempt} 次调用失败 {e.__class__.__name__}，"
                  f"耗时 {elapsed:.2f}s，报错：{e}）")
            if attempt < MAX_RETRIES:
                print(f"  （日志：{MAX_RETRIES - attempt} 秒后重试……）")
                time.sleep(MAX_RETRIES - attempt)   # 第1次失败等2秒，第2次等1秒
    raise RuntimeError(f"重试 {MAX_RETRIES} 次仍失败，放弃本次任务")

# ---------- 新增 2：格式不对就重试的参数解析 ----------
def parse_arguments(tc, messages):
    """模型输出的 arguments 是 JSON 字符串，可能不合法。
    不合法时把报错回传给模型让它重写，最多给 3 次机会。"""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return json.loads(tc.function.arguments)
        except json.JSONDecodeError as e:
            print(f"  （日志：第 {attempt} 次参数格式错误，JSON 解析失败：{e}）")
            print(f"  （日志：原始参数 → {tc.function.arguments!r}，已把报错回传模型重写）")
            if attempt == MAX_RETRIES:
                return None                      # 3次都失败，放弃这个工具调用
            # 把报错作为 user 消息塞回去，请求模型重新生成
            messages.append({"role": "user",
                             "content": f"你的工具参数不是合法 JSON（报错：{e}）。"
                                        f"原始输出：{tc.function.arguments!r}。请重新输出这次工具调用。"})
            resp = call_llm(messages)
            msg = resp.choices[0].message
            if msg.tool_calls:                   # 拿到新的调用，替换旧的继续验证
                tc = msg.tool_calls[0]
    return None
# ---------------------------------------------------

def react(question, history, max_rounds=6):
    """ReAct 循环：想→做→看，直到给出最终答案或超过最大轮数"""
    messages = [
        {"role": "system", "content": build_system(history)},
        {"role": "user", "content": question},
    ]
    total_start = time.time()                    # ← 新增：整题计时开始
    for rnd in range(1, max_rounds + 1):
        resp = call_llm(messages)                # ← 改动：换成带重试的调用
        msg = resp.choices[0].message

        if not msg.tool_calls:                      # 没有行动 → 任务完成
            print(f"\n【最终回答】{msg.content}")
            print(f"  （日志：本任务总耗时 {time.time() - total_start:.2f}s）")
            save_history(history, question, msg.content)
            return msg.content

        if msg.content:                             # Thought（想）
            print(f"\n— 第{rnd}轮 —\n【想】{msg.content}")

        messages.append({"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls})
        for tc in msg.tool_calls:                   # Action（做）
            args = parse_arguments(tc, messages)    # ← 改动：格式不对自动重试
            if args is None:
                print("【看】参数格式 3 次都没修好，跳过该调用")
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": "参数格式错误，此调用作废"})
                continue
            print(f"【做】{tc.function.name}，参数 {args}")
            try:                                    # 工具本身也可能抛错，一并兜住
                result = AVAILABLE[tc.function.name](**args)
            except Exception as e:
                result = f"工具执行出错：{e.__class__.__name__}: {e}"
                print(f"  （日志：工具 {tc.function.name} 执行异常，已作为观察结果回传）")
            print(f"【看】{result}")                # Observation（看）
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

    print(f"  （日志：超过最大轮数 {max_rounds}，总耗时 {time.time() - total_start:.2f}s）")
    return f"超过最大轮数 {max_rounds}，强制停止"

if __name__ == "__main__":
    history = load_history()
    if history:
        print(f"（已恢复 {len(history)} 条历史记忆，来自 {HISTORY_FILE}）")
    while True:
        q = input("\n你的问题（输入 q 退出）：").strip()
        if q.lower() == "q":
            break
        if q:
            react(q, history)
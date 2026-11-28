# agent.py — 正式版 Agent：对外只暴露 run_agent(question)
# 内部封装：ReAct 循环 + 工具调用 + 错误重试 + 计时日志 + json 长期记忆
import json
import time
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

HISTORY_FILE = "agent_history.json"   # 正式版用自己的历史文件，和 react.py 分开
MAX_RETRIES = 3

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

# ---------- 长期记忆 ----------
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

# ---------- 带重试 + 计时的 LLM 调用 ----------
def call_llm(messages):
    for attempt in range(1, MAX_RETRIES + 1):
        start = time.time()
        try:
            resp = client.chat.completions.create(
                model="qwen-plus", messages=messages, tools=TOOLS, tool_choice="auto")
            print(f"  [日志] API 调用成功（第 {attempt} 次），耗时 {time.time() - start:.2f}s")
            return resp
        except Exception as e:
            print(f"  [日志] 第 {attempt} 次调用失败 {e.__class__.__name__}：{e}")
            if attempt < MAX_RETRIES:
                time.sleep(MAX_RETRIES - attempt)
    raise RuntimeError(f"重试 {MAX_RETRIES} 次仍失败")

# ---------- ReAct 主循环 ----------
def run_agent(question, history=None, max_rounds=6, verbose=True):
    """对外唯一入口：传入问题，返回最终答案字符串。
    history 传 None 时自动从磁盘恢复记忆。"""
    if history is None:
        history = load_history()

    system = ("你是一个严谨的助手。每次调用工具前，必须先用一两句话在content里写出你的思考"
              "（格式：思考：...），说明你接下来要做什么、为什么。")
    if history:
        lines = "\n".join(
            f"[{h['time']}] 问：{h['question']} → 答：{h['answer']}"
            for h in history[-5:])
        system += "\n\n以下是历史对话记忆（供你参考）：\n" + lines

    messages = [{"role": "system", "content": system},
                {"role": "user", "content": question}]
    total_start = time.time()
    if verbose:
        print(f"\n{'=' * 50}\n问题：{question}")

    for rnd in range(1, max_rounds + 1):
        resp = call_llm(messages)
        msg = resp.choices[0].message

        if not msg.tool_calls:                       # 没有行动 → 任务完成
            if verbose:
                print(f"【最终回答】{msg.content}")
                print(f"  [日志] 本任务总耗时 {time.time() - total_start:.2f}s")
            save_history(history, question, msg.content)
            return msg.content

        if verbose and msg.content:
            print(f"— 第{rnd}轮 —\n【想】{msg.content}")

        messages.append({"role": "assistant", "content": msg.content, "tool_calls": msg.tool_calls})
        for tc in msg.tool_calls:
            try:                                     # 参数解析兜底
                args = json.loads(tc.function.arguments)
            except json.JSONDecodeError as e:
                if verbose:
                    print(f"  [日志] 参数格式错误：{e}，该调用作废")
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": "参数不是合法 JSON，此调用作废"})
                continue
            if verbose:
                print(f"【做】{tc.function.name}，参数 {args}")
            try:                                     # 工具执行兜底
                result = AVAILABLE[tc.function.name](**args)
            except Exception as e:
                result = f"工具执行出错：{e.__class__.__name__}: {e}"
            if verbose:
                print(f"【看】{result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": str(result)})

    if verbose:
        print(f"  [日志] 超过最大轮数 {max_rounds}，强制停止")
    return f"超过最大轮数 {max_rounds}，强制停止"

# ---------- 验收：连续跑 5 个不同类型的问题 ----------
if __name__ == "__main__":
    history = load_history()
    if history:
        print(f"（已恢复 {len(history)} 条历史记忆）")

    questions = [
        "买100股茅台和200股宁德时代，一共需要多少钱？",   # ① 多步工具链：查2次+算2次
        "比亚迪现在的股价是多少？换算成美元呢（汇率6.9）？",  # ② 查询+计算混搭
        "348乘以7是多少？",                                # ③ 纯计算
        "我之前问过你的所有问题里，哪些涉及股票？",           # ④ 考记忆：不看工具能不能答
        "你好，用一句话介绍你自己",                          # ⑤ 无工具闲聊
    ]
    for q in questions:
        run_agent(q, history=history)

    print(f"\n（共 5 题，历史已写入 {HISTORY_FILE}，当前共 {len(history)} 条记忆）")
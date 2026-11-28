import json
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ===== 1. 工具说明书 =====
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "查询股票实时行情，输入股票代码（如 600519、000001），返回名称、价格、涨跌幅",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "股票代码，6位数字，例如 600519"}
                },
                "required": ["code"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "执行精确的加减乘除运算。任何数值计算都必须调用此工具，不要自己心算。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "第一个数"},
                    "b": {"type": "number", "description": "第二个数"},
                    "op": {"type": "string", "description": "运算符，只能是 + - * / 之一"},
                },
                "required": ["a", "b", "op"],
            },
        },
    },
]

# ===== 2. 工具的执行函数 =====
def get_stock(code):
    mock = {
        "600519": "贵州茅台，现价 1688.50 元，涨跌幅 +2.35%",
        "000001": "平安银行，现价 11.28 元，涨跌幅 -0.87%",
        "601318": "中国平安，现价 48.62 元，涨跌幅 +1.02%",
        "300750": "宁德时代，现价 215.40 元，涨跌幅 +3.20%",
        "002594": "比亚迪，现价 268.90 元，涨跌幅 +1.55%",
    }
    return mock.get(code, f"股票 {code} 暂无数据")

def calculator(a, b, op):
    if op == "+":
        return a + b
    elif op == "-":
        return a - b
    elif op == "*":
        return a * b
    elif op == "/":
        return "不能除以0" if b == 0 else a / b
    else:
        return f"不支持的运算符：{op}"

AVAILABLE_TOOLS = {
    "get_stock": get_stock,
    "calculator": calculator,
}

# ===== 3. 今天要写的函数 =====
def ask_with_tools(question, max_rounds=5, verbose=True):
    """
    问一句话，自动处理工具调用，返回最终回答。
    question    : 用户的问题
    max_rounds  : 最多循环几轮，防止死循环
    verbose     : 是否打印中间过程
    """
    # 每次调用都新建历史，保证互不干扰
    messages = [{"role": "user", "content": question}]

    for round_no in range(1, max_rounds + 1):
        resp = client.chat.completions.create(
            model="qwen-plus",
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        msg = resp.choices[0].message

        # 没有工具调用 → 这就是最终回答
        if not msg.tool_calls:
            if verbose:
                print(f"  [第{round_no}轮] 模型给出最终回答")
            return msg.content

        # 把这一轮模型的调用请求整体加进历史（只加一次，不是每个工具加一次）
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [tc for tc in msg.tool_calls],
        })

        # 执行本轮所有工具调用
        for tc in msg.tool_calls:
            func_name = tc.function.name
            args = json.loads(tc.function.arguments)
            if verbose:
                print(f"  [第{round_no}轮] 调用 {func_name}，参数 {args}")

            try:
                result = AVAILABLE_TOOLS[func_name](**args)
            except Exception as e:
                result = f"工具执行失败：{e}"

            if verbose:
                print(f"            结果 {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result),
            })

    return f"超过最大轮数 {max_rounds}，未得到最终回答"

# ===== 4. 测试 =====
if __name__ == "__main__":
    questions = [
        "比亚迪的股价现在是什么情况？",
        "如果买100股茅台要多少钱？",
        "1688.5 加上 268.9 等于多少？",
        "今天天气怎么样？",          # 故意问一个没工具能回答的
    ]

    for q in questions:
        print("=" * 50)
        print("问：", q)
        answer = ask_with_tools(q)
        print("答：", answer)
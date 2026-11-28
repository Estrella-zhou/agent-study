import json
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# ① 工具说明书：现在有两个工具
tools = [
    {   # 工具1：股票行情（原有的）
        "type": "function",
        "function": {
            "name": "get_stock",
            "description": "查询股票实时行情，输入股票代码（如 600519、000001），返回名称、价格、涨跌幅",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "股票代码，6位数字，例如 600519",
                    }
                },
                "required": ["code"],
            },
        },
    },
    {   # 工具2：计算器（今天新增）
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

# ② 执行函数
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

# ③ 工具字典：两个工具都要登记，key 必须和上面的 name 完全一致
AVAILABLE_TOOLS = {
    "get_stock": get_stock,
    "calculator": calculator,
}

messages = [{"role": "user", "content": "如果买100股茅台要多少钱？"}]

# ④ 循环：模型可能多次调用工具，直到它给出最终回答
while True:
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )

    msg = resp.choices[0].message

    # 没有工具调用 → 模型给出了最终回答，退出循环
    if not msg.tool_calls:
        print("AI 最终回答：", msg.content)
        break

    # 有工具调用 → 执行每一个（可能不止一个）
    print("— 模型提出工具调用 —")
    for tc in msg.tool_calls:
        func_name = tc.function.name
        args = json.loads(tc.function.arguments)
        print(f"调用 {func_name}，参数：{args}")

        tool_result = AVAILABLE_TOOLS[func_name](**args)
        print(f"结果：{tool_result}")

        messages.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [tc],
        })

        messages.append({
            "role": "tool",
            "tool_call_id": tc.id,
            "content": str(tool_result),
        })
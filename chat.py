from openai import OpenAI

# 1. 读取 API key
with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

# 2. 连接阿里云百炼
client = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# 3. 对话历史列表，初始为空
history = []

# 4. 可以加一个系统设定（可选，想加就加，不想加留空）
system_prompt = "你是一个友好的AI助手，回答简洁清晰。"
if system_prompt:
    history.append({"role": "system", "content": system_prompt})

print("=== 聊天机器人已启动，输入 exit 退出 ===")

# 5. 循环对话
while True:
    user_input = input("你：")  # 等你输入

    # 输入 exit（不区分大小写）就退出
    if user_input.strip().lower() == "exit":
        print("再见！")
        break

    # 把你的话加进历史
    history.append({"role": "user", "content": user_input})

    # 调用模型，传完整历史
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=history,
        temperature=0.7,
    )

    # 取出回复
    reply = resp.choices[0].message.content

    # 把AI的回复也加进历史（关键！这样下一轮它才记得）
    history.append({"role": "assistant", "content": reply})

    # 打印回复
    print("AI：", reply)
    print()  # 空一行，好看
# day01.py —— 第一次调用大模型
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(
    api_key=key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

# resp = client.chat.completions.create(
#     model="qwen-plus",
#     temperature=0,
#     messages=[
#         {"role": "user", "content": "帮我把「统计学」翻译成英文"},
#         {"role": "assistant", "content": "统计学的英文是 Statistics。"},
#         {"role": "user", "content": "那「数据分析」呢？"},
#         {"role": "assistant", "content": "数据分析的英文是 Data Analysis。"},
#         {"role": "user", "content": "我刚才问了你什么？"},
#     ],
# )
# print(resp.choices[0].message.content)

# resp = client.chat.completions.create(
#     model="qwen-plus",
#     messages=[{"role": "user", "content": "用一句话解释什么是统计学"}],
#     stream=True,          # ← 关键：打开流式
# )
#
# for chunk in resp:
#     if chunk.choices and chunk.choices[0].delta.content:
#         print(chunk.choices[0].delta.content, end="", flush=True)
# print()                   # 输出完换行

resp2 = client.chat.completions.create(
    model="qwen-plus",
    messages=[{"role": "user", "content": "用一句话解释什么是统计学"}],
)
print(resp2.usage)
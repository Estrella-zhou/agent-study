# chain.py — Workflow1 提示链：大纲LLM → 检查门(程序化) → 正文LLM
import time
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

def chat(system, user):
    resp = client.chat.completions.create(
        model="qwen-plus",
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}])
    usage = resp.usage
    return resp.choices[0].message.content, (usage.prompt_tokens, usage.completion_tokens)

# ---------- 新增：检查门（纯代码规则，不调 LLM） ----------
def check_outline(outline, min_items=3, max_items=4):
    """返回错误列表；空列表 = 合格通过"""
    lines = [l.strip() for l in outline.strip().splitlines() if l.strip()]
    errs = []
    if not (min_items <= len(lines) <= max_items):
        errs.append(f"大纲条数应为 {min_items}~{max_items} 条，实际 {len(lines)} 条")
    for i, l in enumerate(lines, 1):
        if not l.startswith(str(i)):
            errs.append(f"第{i}条未以序号 {i} 开头：{l[:15]}...")
        if len(l) < 8:
            errs.append(f"第{i}条太短（{len(l)}字），缺少信息量")
    return errs

# ---------- 改造：大纲环节带上检查门 + 不合格重来 ----------
def make_outline(topic, max_retries=1):
    """生成大纲 → 过检查门 → 不合格把报错回传给模型自修，最多重来 max_retries 次"""
    system = ("你是一名写作策划。针对用户给的主题，输出一份 3~4 条的中文写作大纲，"
              "每条一行、以序号开头，不要写正文以外的内容。")
    user = f"主题：{topic}"
    for attempt in range(max_retries + 1):        # 首次 + 重试次数
        outline, tk = chat(system, user)
        errs = check_outline(outline)
        if not errs:                              # 门通过 → 放行
            print(f"  [检查门] 第{attempt + 1}次生成：通过 ✔")
            return outline, tk
        print(f"  [检查门] 第{attempt + 1}次生成：不合格 ✘，原因：{'；'.join(errs)}")
        if attempt < max_retries:                 # 还有重试机会 → 把错误塞回去让模型自修
            print("  [检查门] 已把不合格原因回传，要求重新生成……")
            user = (f"主题：{topic}\n\n你上次的稿子没通过程序检查，问题：{';'.join(errs)}。"
                    f"请修正以上问题后重新输出完整大纲。")
    return outline, tk                            # 重试用尽 → 放行最后一次（让流程能走下去）

# ---------- 第 2 环：写正文（未改动） ----------
def write_article(topic, outline):
    system = ("你是思政课写作助手。严格按给出的大纲写一篇约 300 字的短文，"
              "分点展开，最后一句做总结。")
    user = f"主题：{topic}\n大纲：\n{outline}"
    return chat(system, user)

if __name__ == "__main__":
    topic = input("请输入写作主题：").strip()
    total_start = time.time()

    outline, tk1 = make_outline(topic)
    print(f"\n========== 大纲（prompt={tk1[0]}, completion={tk1[1]}）==========\n{outline}")

    article, tk2 = write_article(topic, outline)
    print(f"\n========== 正文（prompt={tk2[0]}, completion={tk2[1]}）==========\n{article}")

    print(f"\n（总耗时 {time.time() - total_start:.1f}s，"
          f"合计 prompt={tk1[0]+tk2[0]}，completion={tk1[1]+tk2[1]}）")
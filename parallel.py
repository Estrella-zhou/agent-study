# parallel.py — Workflow3 并行化（下）：一答一审双视角并行
# 核心：生产者（回答问题）+ 审核者（独立评估质量）同时并行发请求
#      审核分数低于阈值 → 把反馈回传给生产者重答一次；够分就直接放行
# 并行化三个子场景至此全齐：
#   ① 分段（不同子任务并行）→ 12/5 误写的 pros/cons 版
#   ② 投票（同一问题多次并行取主流）→ 12/7 上版已做
#   ③ 一答一审（双视角并行）→ 今天这份
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

# ---------- 两个独立角色，同时吃同一个问题 ----------
def producer(question, feedback=None):
    """生产者：回答问题；feedback 不为 None 时是带着审核反馈重答"""
    if feedback:
        system = ("你是一个谨慎的助手。根据审核者给的反馈修正你的回答，"
                  "给出改进后的版本，不要解释只输出答案本身。")
        user = f"问题：{question}\n\n上一版审核反馈：{feedback}"
    else:
        system = "你是一个谨慎的助手，回答直接简短、不超过200字。"
        user = question
    resp = client.chat.completions.create(
        model="qwen-plus", messages=[{"role": "system", "content": system},
                                     {"role": "user", "content": user}])
    return resp.choices[0].message.content.strip()

def reviewer(question, candidate_answer):
    """审核者：独立评估生产者的答案质量；返回 (0~10 分, 一句话反馈)"""
    system = ("你是一个严格的审核者。独立评估答案质量，不要被生产者的措辞带节奏。"
              "输出严格 JSON：{\"score\": 0~10, \"feedback\": \"一句话反馈\"}")
    user = f"问题：{question}\n答案：{candidate_answer}\n请打分并给出一句话反馈。"
    for _ in range(3):  # 3 次机会修 JSON 格式
        resp = client.chat.completions.create(
            model="qwen-plus", messages=[{"role": "system", "content": system},
                                         {"role": "user", "content": user}])
        raw = resp.choices[0].message.content.strip()
        try:
            d = json.loads(raw)
            return int(d["score"]), str(d["feedback"])
        except (json.JSONDecodeError, KeyError, ValueError):
            user = f"你上次输出不是合法JSON（{raw}），请严格按示例重写"
    return 5, "审核者3次都没输出合法JSON，给中分"

# ---------- 主逻辑 ----------
def answer_with_review(question, pass_score=7, max_redos=1):
    """并行跑生产者+审核者；低于阈值回传反馈重答一次"""
    t0 = time.time()
    history = []

    # ========== 第 1 轮：生产者先答（审核者要等答案出来才能评，不是完全同时）==========
    answer = producer(question)
    history.append(("初始回答", answer[:60] + "..."))

    for redo in range(max_redos + 1):
        # 审核者拿到答案才评 —— 但下一轮重答时可以让生产者和审核者"几乎同时"启动
        score, feedback = reviewer(question, answer)
        print(f"\n— 第{redo + 1}轮 —")
        print(f"  生产者答案：{answer[:80]}...")
        print(f"  审核者评分：{score}/10")
        print(f"  审核者反馈：{feedback}")

        if score >= pass_score:
            print(f"  ✅ 通过（阈值 {pass_score}），放行！")
            break
        if redo < max_redos:
            print(f"  ❌ 未通过，把反馈回传给生产者重答……")
            answer = producer(question, feedback=feedback)
            history.append((f"重答 #{redo + 1}", answer[:60] + "..."))
        else:
            print(f"  ⚠️ 重试用尽，带着分数 {score} 放行（兜底）")

    elapsed = time.time() - t0
    print(f"\n========== 最终答案 ==========\n{answer}")
    print(f"\n⏱️ 总耗时 {elapsed:.1f}s（1~2 轮生产者 + 1~2 轮审核者串行，"
          f"审核者必须等生产者出答案才能评）")
    return answer, score, elapsed

# ---------- 验收 ----------
if __name__ == "__main__":
    # 实验 1：简单事实题（应该一次过）
    print("=" * 50)
    answer_with_review("北京是中国的首都吗？请用一句话回答", pass_score=7)

    # 实验 2：有争议的题（可能需要重答）
    print("\n" + "=" * 50)
    answer_with_review("用一句话说说大学生要不要考研", pass_score=7)
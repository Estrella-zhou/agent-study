# parallel_compare.py — 独立对照实验脚本（投票版，内嵌所有函数，不依赖 parallel.py）
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

# ---------- 内嵌投票版全部函数 ----------
def ask_once(question, temperature=0.7):
    resp = client.chat.completions.create(
        model="qwen-plus", temperature=temperature,
        messages=[{"role": "system", "content": "你是一个谨慎的助手，回答直接简短。"},
                  {"role": "user", "content": question}])
    return resp.choices[0].message.content.strip()

def vote(answers):
    normalized = [a.rstrip("。！？.!? \n") for a in answers]
    counts = Counter(normalized)
    print(f"  [投票统计] {len(answers)} 份答案里：")
    for ans, cnt in counts.most_common():
        print(f"    '{ans[:45]}...' 出现 {cnt} 次")
    top = counts.most_common(1)[0][0]
    for orig in answers:
        if orig.rstrip("。！？.!? \n") == top:
            return orig, counts.most_common(1)[0][1]

def parallel_ask(question, n=3):
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n) as pool:
        answers = list(pool.map(lambda _: ask_once(question), range(n)))
    elapsed = time.time() - t0
    winner, votes = vote(answers)
    return winner, votes, elapsed, answers

# ---------- 内嵌对照实验 ----------
def serial_ask(question, n=3):
    t0 = time.time()
    answers = [ask_once(question) for _ in range(n)]
    return answers, time.time() - t0

def compare(question, n=3):
    print(f"\n{'=' * 60}")
    print(f"对照实验：「{question}」（各发 {n} 次）")
    print(f"{'=' * 60}")
    answers_s, time_s = serial_ask(question, n)
    answers_p, votes, time_p, _ = parallel_ask(question, n)
    avg_s, avg_p = time_s / n, time_p / n
    speedup = time_s / time_p
    print(f"\n{'模式':<10} {'总耗时':>8} {'均耗时':>10} {'加速比':>8}")
    print(f"{'串行':<10} {time_s:>7.2f}s {avg_s:>9.2f}s  {'基线':>7}")
    print(f"{'并行':<10} {time_p:>7.2f}s {avg_p:>9.2f}s  {speedup:>7.2f}×")
    print(f"\n答案抽查：串行#1={answers_s[0][:40]}，并行#1={answers_p[0][:40]}")

if __name__ == "__main__":
    compare("中国的首都是哪个城市？", n=3)
    compare("用两句话介绍中国的首都北京", n=3)
    # 投票质量验证
    print("\n>>> 投票质量验证：中国有多少个省级行政区？（正确答案 34）")
    _, _, _, all_answers = parallel_ask("中国有多少个省级行政区？", n=5)
    correct = sum(1 for a in all_answers if "34" in a)
    print(f"  并行发 5 次，答对率 {correct}/5；单次：{ask_once('中国有多少个省级行政区？')}")
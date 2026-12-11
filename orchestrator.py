# orchestrator.py — Workflow4 协调器-工作者（Orchestrator-Workers）
# 核心：中央LLM动态拆任务 → 派发给多个工作者（可并行）→ 汇总
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

with open("key.txt", "r", encoding="utf-8") as f:
    key = f.read().strip()

client = OpenAI(api_key=key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

# ---------- 通用 chat 封装 ----------
def chat(system, user, temperature=0.3):
    resp = client.chat.completions.create(
        model="qwen-plus", temperature=temperature,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}])
    return resp.choices[0].message.content

# ---------- 三个工作者（两种类型：纯代码 / 小LLM） ----------
def worker_data_fetch(task_input):
    """纯代码工作者：硬编码返回2023新能源汽车核心数据（零token成本）"""
    data = {
        "2023年中国新能源汽车销量": "949.5万辆，同比增长35.8%",
        "比亚迪2023销量": "302万辆，全球第一",
        "政策关键词": "购置税减免、双积分、下乡补贴",
        "技术趋势": "磷酸铁锂占比超60%、800V高压平台成风口",
        "主要玩家": "比亚迪/特斯拉/广汽埃安/理想/蔚来/小鹏",
    }
    # 从硬编码里找匹配的条目
    matched = [v for k, v in data.items() if any(kw in k for kw in task_input.split())]
    if matched:
        return "【数据专员】" + "；".join(matched[:2])
    return "【数据专员】暂无匹配数据（仅收录2023年核心条目）"

def worker_researcher(task_input):
    """小LLM工作者：针对某个子主题写3条要点"""
    system = "你是调研助理。针对用户的子任务，输出3条简洁要点，每条一行、以序号开头，不要超过150字。"
    result = chat(system, f"子任务：{task_input}")
    return f"【调研专员】{result}"

def worker_formatter(combined_results):
    """纯代码工作者：把多个工作者的输出整理成编号要点"""
    lines = [l.strip() for l in combined_results.strip().splitlines() if l.strip()]
    # 去重 + 编号
    seen = set()
    unique = []
    for l in lines:
        clean = l.lstrip("0123456789.、 ")
        if clean not in seen:
            seen.add(clean)
            unique.append(clean)
    return "\n".join(f"{i+1}. {item}" for i, item in enumerate(unique[:8]))

# ---------- 工作者注册表（协调器要通过名字选） ----------
WORKERS = {
    "data_fetch": worker_data_fetch,
    "researcher": worker_researcher,
}

# ---------- 核心：协调器（拆任务 + 派活 + 汇总） ----------
def orchestrate(main_task, max_subtasks=5):
    """协调器三段式：拆任务 → 派发执行 → 汇总"""
    t0 = time.time()
    total_tk = 0

    # ========== 第1段：拆任务（LLM动态规划） ==========
    planner_sys = ("你是项目经理。把用户给的大任务拆成 2~5 个可独立执行的子任务。"
                   "每个子任务指定一个工作者类型："
                   "- data_fetch：适合查硬编码的固定数据（比如销量、政策关键词）"
                   "- researcher：适合需要LLM调研的开放式子任务（比如趋势分析、品牌对比）"
                   "严格输出JSON数组，示例："
                   '[{"task":"2023年新能源汽车总销量","worker":"data_fetch"},'
                   '{"task":"比亚迪与特斯拉的竞争态势","worker":"researcher"}]'
                   "只输出JSON，不要解释文字。")
    for attempt in range(3):  # 给协调器3次机会修正JSON格式
        plan_raw = chat(planner_sys, f"大任务：{main_task}")
        try:
            plan = json.loads(plan_raw)
            assert isinstance(plan, list) and 2 <= len(plan) <= max_subtasks
            break
        except (json.JSONDecodeError, AssertionError) as e:
            print(f"  [协调器] 第{attempt+1}次拆任务格式错误：{e}")
            planner_sys = ("刚才输出不是合法JSON或条数不对，请严格按示例重写。"
                           f"原始输出：{plan_raw}")
    else:
        raise RuntimeError("协调器3次都拆不出合法子任务")

    print(f"\n✅ 协调器拆出 {len(plan)} 个子任务：")
    for i, p in enumerate(plan, 1):
        print(f"   {i}. [{p['worker']}] {p['task']}")

    # ========== 第2段：派发执行（并行跑所有子任务） ==========
    results = [None] * len(plan)
    with ThreadPoolExecutor(max_workers=len(plan)) as pool:
        future_map = {
            pool.submit(WORKERS[p["worker"]], p["task"]): i
            for i, p in enumerate(plan)
            if p["worker"] in WORKERS  # 白名单兜底
        }
        for future in as_completed(future_map):
            idx = future_map[future]
            try:
                results[idx] = future.result()
                print(f"   🏁 子任务{idx+1}完成：{results[idx][:40]}...")
            except Exception as e:
                results[idx] = f"子任务执行失败：{e}"

    # ========== 第3段：汇总（协调器把工作结果合成最终报告） ==========
    gathered = "\n\n".join(results)
    formatter = worker_formatter(gathered)  # 先纯代码去重编号
    summary_sys = ("你是行业分析师。根据给出的多个工作者的调研结果，"
                   "用约200字写出一段连贯的行业洞察，开头点明核心结论，"
                   "中间分2~3个维度展开，最后一句给建议。")
    final = chat(summary_sys, f"大任务：{main_task}\n\n工作者产出汇总：\n{formatter}")

    elapsed = time.time() - t0
    print(f"\n========== 协调器最终报告 ==========\n{final}")
    print(f"\n⏱️ 总耗时 {elapsed:.1f}s（协调器3次LLM + {len(plan)}个工作者并行）")
    return final

# ---------- 验收 ----------
if __name__ == "__main__":
    # 用例1：大任务（协调器需要动态拆解，不是代码预设的）
    orchestrate("帮我调研2023年中国新能源汽车行业的核心情况，给出3个关键洞察")

    # 用例2：边界测试（简单问题，协调器应该只拆2个，不多拆）
    print("\n" + "=" * 50)
    orchestrate("比较比亚迪和特斯拉2023年的销量表现")

    # 用例3（第40行重点）：跨领域复杂问题，不在硬编码库里，看拆分是否合理
    print("\n" + "=" * 50)
    orchestrate("帮我调研2024年中国现制咖啡连锁行业的竞争格局"
                "（瑞幸、星巴克、库迪），并给一个想入场的新品牌3条关键建议")
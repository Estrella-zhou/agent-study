# chunk.py — 文档切块实验：RAG 的第一步

# 一段模拟的公司报销制度文档（真实场景里这是从 PDF/Word 里读出来的）
DOC = """员工差旅报销制度

第一条 报销范围。员工出差产生的交通费、住宿费、餐费可以报销。交通费以实际票据为准，高铁二等座、经济舱以内据实报销。

第二条 住宿标准。一线城市住宿标准为每晚600元，其他城市为每晚400元。超出部分需提前申请特批，否则不予报销。

第三条 报销流程。员工需在出差返回后7个工作日内，登录OA系统，进入财务模块，选择差旅报销，上传发票照片，填写出差事由和金额明细。

第四条 审批权限。报销金额在5000元以内的，由部门主管审批；5000元以上的，需部门总监加签；超过2万元的，需财务总监审批。

第五条 报销时效。逾期未提交的报销申请，系统将自动关闭该笔报销入口，需填写逾期说明并经部门主管同意后方可重新提交。"""

# ========== 版本1：按字数切 ==========
def chunk_by_size(text, size=200, overlap=0):
    """
    固定字数切一刀。
    size   : 每块最多多少字
    overlap: 相邻两块重叠多少字（防止一句话被切断后检索不到）
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start = end - overlap   # 回退 overlap 个字，形成重叠
    return chunks

# ========== 版本2：按段落切 ==========
def chunk_by_paragraph(text, max_size=200):
    """
    按空行分段，一段一块。
    如果某段太长超过 max_size，就再对半切。
    """
    chunks = []
    for para in text.split("\n\n"):        # 按空行分段
        para = para.strip()
        if not para:
            continue
        # 太长的段落强行对半切
        while len(para) > max_size:
            mid = len(para) // 2
            chunks.append(para[:mid])
            para = para[mid:]
        chunks.append(para)
    return chunks

# ========== 对比两个版本 ==========
if __name__ == "__main__":
    v1 = chunk_by_size(DOC, size=200, overlap=0)
    v2 = chunk_by_paragraph(DOC)

    print(f"原文总长：{len(DOC)} 字")
    print(f"\n===== 版本1：按字数切（100字/块，重叠20）→ 共 {len(v1)} 块 =====")
    for i, c in enumerate(v1, 1):
        print(f"[块{i}] {len(c)}字 | {c[:40]}...")

    print(f"\n===== 版本2：按段落切 → 共 {len(v2)} 块 =====")
    for i, c in enumerate(v2, 1):
        print(f"[块{i}] {len(c)}字 | {c[:40]}...")
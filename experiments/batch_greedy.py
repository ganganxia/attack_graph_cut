import os
import pickle
import csv
import time
import re
import networkx as nx

# ================= 配置区域 =================
DATA_DIR = "../data"  # 数据文件夹路径
OUTPUT_CSV = "../results_threshold5/greedy_results.csv"  # 结果保存路径
TARGET_THRESHOLD = 5  # 目标阈值
FILE_PATTERN = re.compile(r"^\d+_\d+_(\d+)\.pkl$")  # 匹配文件名的正则


# ===========================================

def calculate_threat(G, s, t, cut_edges_set=None):
    """
    辅助函数：计算当前图从 s 到 t 的威胁值 F(t)
    cut_edges_set: 已经被切掉的边集合 {(u,v), ...}
    """
    if cut_edges_set is None:
        cut_edges_set = set()

    # 1. 拓扑排序
    try:
        topo_order = list(nx.topological_sort(G))
    except nx.NetworkXUnfeasible:
        return float('inf')  # 有环，视为无穷大风险

    # 2. DP 计算 F(v)
    F = {node: 0.0 for node in G.nodes()}
    F[s] = 1.0

    for u in topo_order:
        if u == s: continue
        incoming_threat = 0.0
        for v in G.predecessors(u):
            # 如果边已经被切断，则跳过
            if (v, u) in cut_edges_set:
                continue

            # 获取概率
            edge_data = G.get_edge_data(v, u)
            if edge_data:
                p = edge_data.get('probability', edge_data.get('weight', 0.5))
                incoming_threat += F[v] * p
        F[u] = incoming_threat

    return F.get(t, 0.0)


def solve_core_logic(G, s, t, threshold):
    """
    贪心算法核心逻辑 (修改版，返回统计数据)
    """
    # 初始状态
    initial_threat = calculate_threat(G, s, t)

    # 如果初始就已经达标
    if initial_threat <= threshold:
        return {
            'cut_edges_count': 0,
            'initial_threat': initial_threat,
            'final_threat': initial_threat,
            'cut_details': []
        }

    cut_edges = []
    current_G = G.copy()  # 操作副本
    current_threat = initial_threat

    # 贪心循环
    while current_threat > threshold:
        # A. 准备数据
        try:
            topo_order = list(nx.topological_sort(current_G))
        except:
            break  # 出现环，停止

        # B. 前向 DP F(u)
        F = {node: 0.0 for node in current_G.nodes()}
        F[s] = 1.0
        for u in topo_order:
            if u == s: continue
            val = 0.0
            for v in current_G.predecessors(u):
                p = current_G[v][u].get('probability', 0.5)
                val += F[v] * p
            F[u] = val

        # C. 后向 DP B(v)
        B = {node: 0.0 for node in current_G.nodes()}
        B[t] = 1.0
        for u in reversed(topo_order):
            if u == t: continue
            val = 0.0
            for v in current_G.successors(u):
                p = current_G[u][v].get('probability', 0.5)
                val += p * B[v]
            B[u] = val

        # D. 找最大贡献边
        best_edge = None
        max_contrib = -1.0

        for u, v, data in current_G.edges(data=True):
            p = data.get('probability', 0.5)
            # Contribution = F(u) * p * B(v)
            contrib = F[u] * p * B[v]
            if contrib > max_contrib:
                max_contrib = contrib
                best_edge = (u, v)

        # E. 执行切断
        if best_edge:
            current_G.remove_edge(*best_edge)
            cut_edges.append(best_edge)
            # 重新计算威胁值 (也可以用 max_contrib 估算，但重算最准)
            current_threat = calculate_threat(current_G, s, t)
        else:
            break  # 没边可切了

    return {
        'cut_edges_count': len(cut_edges),
        'initial_threat': initial_threat,
        'final_threat': current_threat,
        'cut_details': str(cut_edges)  # 转字符串方便存csv
    }


def get_processed_files(csv_path):
    """读取 CSV 获取已处理的文件名集合"""
    processed = set()
    if os.path.exists(csv_path):
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['filename']:
                    processed.add(row['filename'])
    return processed


def main():
    # 1. 准备 CSV 表头
    headers = [
        'filename', 'nodes', 'edges',
        'threshold', 'initial_threat', 'final_threat',
        'cut_count', 'time_seconds', 'status'
    ]

    # 如果文件不存在，写入表头
    file_exists = os.path.exists(OUTPUT_CSV)

    # 2. 获取待处理文件列表
    if not os.path.exists(DATA_DIR):
        print(f"❌ 错误: 数据目录 {DATA_DIR} 不存在")
        return

    all_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.pkl')]

    # 按数字索引排序 (比如 50_500_1.pkl, 50_500_2.pkl)
    # 提取文件名中的最后一个数字进行排序
    def sort_key(fname):
        match = FILE_PATTERN.search(fname)
        return int(match.group(1)) if match else -1

    all_files.sort(key=sort_key)

    # 3. 检查断点 (Resume)
    processed_files = get_processed_files(OUTPUT_CSV)
    todo_files = [f for f in all_files if f not in processed_files]

    print(f"📂 发现总文件: {len(all_files)}")
    print(f"⏭️  已处理: {len(processed_files)}")
    print(f"🚀 待处理: {len(todo_files)}")
    print("=" * 50)

    # 4. 打开 CSV 准备追加写入 ('a' mode)
    # 使用 newline='' 防止 Windows 下多余空行
    with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists:
            writer.writeheader()

        # 5. 批量循环
        for idx, filename in enumerate(todo_files):
            file_path = os.path.join(DATA_DIR, filename)
            print(f"[{idx + 1}/{len(todo_files)}] 处理中: {filename} ...", end="", flush=True)

            start_time = time.time()
            try:
                # --- 加载图 ---
                with open(file_path, 'rb') as pf:
                    G = pickle.load(pf)

                nodes = list(G.nodes())
                s_node = 0
                t_node = max(nodes) if nodes else 0
                num_nodes = G.number_of_nodes()
                num_edges = G.number_of_edges()

                # --- 运行贪心算法 ---
                result = solve_core_logic(G, s_node, t_node, TARGET_THRESHOLD)

                elapsed = time.time() - start_time

                # --- 写入结果 ---
                row = {
                    'filename': filename,
                    'nodes': num_nodes,
                    'edges': num_edges,
                    'threshold': TARGET_THRESHOLD,
                    'initial_threat': f"{result['initial_threat']:.4f}",
                    'final_threat': f"{result['final_threat']:.4f}",
                    'cut_count': result['cut_edges_count'],
                    'time_seconds': f"{elapsed:.4f}",
                    'status': 'Success'
                }
                writer.writerow(row)
                f.flush()  # 强制写入硬盘，确保断电不丢失

                print(f" 完成 ✅ (切边: {result['cut_edges_count']}, 耗时: {elapsed:.2f}s)")

            except Exception as e:
                print(f" 失败 ❌ ({e})")
                # 记录错误行
                err_row = {
                    'filename': filename,
                    'status': f"Error: {str(e)}"
                }
                writer.writerow(err_row)
                f.flush()

    print("\n🎉 所有任务处理完成！结果已保存至", OUTPUT_CSV)


if __name__ == "__main__":
    main()
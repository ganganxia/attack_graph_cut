import networkx as nx
import os
import pickle
import csv
import time
import re

# ================= 配置区域 =================
DATA_DIR = "../data"  # 数据文件夹路径
OUTPUT_CSV = "../results_threshold5/min_cut_results.csv"  # 结果保存路径
FILE_PATTERN = re.compile(r"^\d+_\d+_(\d+)\.pkl$")  # 文件名匹配正则


# ===========================================

def solve_min_cut_core(G, s, t):
    """
    使用 NetworkX 的标准最大流最小割算法求解
    目标：找到切断边数最少的方案，使得 s 和 t 完全不连通
    """
    # 1. 设置容量 (Capacity)
    # 我们希望最小化“切边数量”，所以将所有边的容量设为 1。
    # 这样，最小割的值就等于最少需要切断的边数。
    for u, v in G.edges():
        G[u][v]['capacity'] = 1.0

    try:
        # 2. 计算最小割
        # nx.minimum_cut 返回 (cut_value, partition)
        # partition 是两个节点集合 (reachable_from_s, non_reachable)
        cut_value, partition = nx.minimum_cut(G, s, t, capacity='capacity')
        reachable, non_reachable = partition

        # 3. 找出具体的切边
        # 割边集合 = 所有从“可达集”指向“不可达集”的边
        cut_edges = []
        for u in reachable:
            for v in G.successors(u):
                if v in non_reachable:
                    cut_edges.append((u, v))

        return {
            'status': 'Optimal',
            'cut_count': int(cut_value),
            'cut_details': str(cut_edges)
        }

    except Exception as e:
        return {
            'status': f"Error: {str(e)}",
            'cut_count': 0,
            'cut_details': "[]"
        }


def calculate_initial_threat(G, s, t):
    """辅助函数：计算初始威胁值（仅用于记录对比）"""
    if not nx.is_directed_acyclic_graph(G): return -1.0
    try:
        topo_order = list(nx.topological_sort(G))
    except:
        return -1.0

    F = {node: 0.0 for node in G.nodes()}
    F[s] = 1.0
    for u in topo_order:
        if u == s: continue
        val = 0.0
        for v in G.predecessors(u):
            p = G[v][u].get('probability', G[v][u].get('weight', 0.5))
            val += F[v] * p
        F[u] = val
    return F.get(t, 0.0)


def get_processed_files(csv_path):
    processed = set()
    if os.path.exists(csv_path):
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['filename']: processed.add(row['filename'])
    return processed


def main():
    # 表头设计：不需要 Threshold，因为隐含为 0
    headers = [
        'filename', 'nodes', 'edges',
        'initial_threat', 'min_cut_count',  # 这是理论最小全切数
        'time_seconds', 'status'
    ]

    file_exists = os.path.exists(OUTPUT_CSV)

    if not os.path.exists(DATA_DIR):
        print(f"❌ 错误: 数据目录 {DATA_DIR} 不存在")
        return

    all_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.pkl')]

    # 排序
    def sort_key(fname):
        match = FILE_PATTERN.search(fname)
        return int(match.group(1)) if match else -1

    all_files.sort(key=sort_key)

    # 断点续传
    processed_files = get_processed_files(OUTPUT_CSV)
    todo_files = [f for f in all_files if f not in processed_files]

    print(f"🚀 Min-Cut (全阻断) 基准测试启动")
    print(f"📂 总文件: {len(all_files)} | ⏭️ 跳过: {len(processed_files)} | ⚡ 待办: {len(todo_files)}")
    print("=" * 60)

    with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists: writer.writeheader()

        for idx, filename in enumerate(todo_files):
            file_path = os.path.join(DATA_DIR, filename)
            print(f"[{idx + 1}/{len(todo_files)}] 处理: {filename} ... ", end="", flush=True)

            start_time = time.time()
            try:
                # 加载图
                with open(file_path, 'rb') as pf:
                    G = pickle.load(pf)
                nodes = list(G.nodes())
                s_node = 0
                t_node = max(nodes) if nodes else 0

                # 1. 算一下初始威胁
                init_threat = calculate_initial_threat(G, s_node, t_node)

                # 2. 算最小割 (核心)
                res = solve_min_cut_core(G, s_node, t_node)

                elapsed = time.time() - start_time

                row = {
                    'filename': filename,
                    'nodes': G.number_of_nodes(),
                    'edges': G.number_of_edges(),
                    'initial_threat': f"{init_threat:.4f}",
                    'min_cut_count': res['cut_count'],
                    'time_seconds': f"{elapsed:.4f}",
                    'status': res['status']
                }
                writer.writerow(row)
                f.flush()

                print(f"✅ 最小割: {res['cut_count']} 条 (耗时: {elapsed:.4f}s)")

            except Exception as e:
                print(f"❌ 失败: {e}")
                err_row = {'filename': filename, 'status': f"Error: {str(e)}"}
                writer.writerow(err_row)
                f.flush()

    print(f"\n🎉 Min-Cut 基准计算完成！结果已保存至 {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
import pulp
import networkx as nx
import os
import pickle
import csv
import time
import re

# ================= 配置区域 =================
DATA_DIR = "../data_3"  # 数据文件夹路径
OUTPUT_CSV = "../results_3/milp_results.csv"  # 结果保存路径
TARGET_THRESHOLD = 0.2# 目标阈值
FILE_PATTERN = re.compile(r"^\d+_\d+_(\d+)\.pkl$")  # 文件名匹配正则


# ===========================================

def solve_milp_core(G, source_node, target_node, threshold):
    """
    MILP 核心求解逻辑 (封装版，不直接打印，返回结果字典)
    """
    # ---------------------------------------------------------
    # 1. 预处理: Big-M 计算 (用于线性化约束)
    # ---------------------------------------------------------
    if not nx.is_directed_acyclic_graph(G):
        return {'status': 'Error: Cycle detected', 'cut_count': 0, 'final_threat': -1}

    try:
        topo_order = list(nx.topological_sort(G))
    except:
        return {'status': 'Error: Topo sort failed', 'cut_count': 0, 'final_threat': -1}

    # 计算每个点的最大可能威胁值 (Big-M)
    M_values = {node: 0.0 for node in G.nodes()}
    M_values[source_node] = 1.0

    for u in topo_order:
        if u == source_node: continue
        incoming_val = 0
        for v, _ in G.in_edges(u):
            edge_data = G.get_edge_data(v, u)
            p = edge_data.get('probability', edge_data.get('weight', 0.5))
            incoming_val += M_values[v] * p
        M_values[u] = incoming_val

    initial_threat = M_values.get(target_node, 0)

    # 如果初始状态就已经满足阈值
    if initial_threat <= threshold:
        return {
            'status': 'Optimal (No cuts needed)',
            'cut_count': 0,
            'initial_threat': initial_threat,
            'final_threat': initial_threat,
            'cut_details': []
        }

    # ---------------------------------------------------------
    # 2. 建立 PuLP 模型
    # ---------------------------------------------------------
    prob = pulp.LpProblem("MinCut_ThreatSum", pulp.LpMinimize)

    edges_list = []
    for u, v, data in G.edges(data=True):
        p = data.get('probability', data.get('weight', 0.5))
        edges_list.append((u, v, p))

    # 变量定义
    x = {}  # Binary: 1=保留, 0=切断
    y = {}  # Continuous: 线性化辅助变量
    F = {}  # Continuous: 节点累积威胁值

    for u, v, p in edges_list:
        x[u, v] = pulp.LpVariable(f"x_{u}_{v}", cat='Binary')
        y[u, v] = pulp.LpVariable(f"y_{u}_{v}", lowBound=0)

    for v in G.nodes():
        F[v] = pulp.LpVariable(f"F_{v}", lowBound=0)

    # 目标函数：最小化切断的边数 (即最大化保留的边数)
    # Minimizing cuts is equivalent to Maximizing sum(x)
    # 这里我们要最小化 (1-x)，即最小化切边数
    prob += pulp.lpSum([(1 - x[u, v]) for u, v, _ in edges_list]), "Minimize_Cuts"

    # 约束条件
    prob += (F[source_node] == 1.0), "Init_Source"

    # 构建入边映射以方便查询
    in_edges_map = {node: [] for node in G.nodes()}
    for u, v, p in edges_list:
        in_edges_map[v].append((u, v, p))

    # 流量平衡约束
    for v in G.nodes():
        if v == source_node: continue
        if not in_edges_map[v]:
            prob += (F[v] == 0), f"Flow_Zero_{v}"
        else:
            # F[v] = sum(p * y[u,v])
            prob += (F[v] == pulp.lpSum([p * y[u, v] for u, v, p in in_edges_map[v]])), f"Flow_{v}"

    # McCormick Envelopes (线性化 y = F * x)
    # y[u,v] 必须等于 F[u] * x[u,v]
    for u, v, p in edges_list:
        M_u = M_values[u]  # 使用预计算的 tight Big-M
        # 1. y <= F
        prob += (y[u, v] <= F[u])
        # 2. y <= M * x
        prob += (y[u, v] <= M_u * x[u, v])
        # 3. y >= F - M(1-x)
        prob += (y[u, v] >= F[u] - M_u * (1 - x[u, v]))

    # 最终阈值约束
    prob += (F[target_node] <= threshold), "Threat_Threshold"

    # ---------------------------------------------------------
    # 3. 求解
    # ---------------------------------------------------------
    # msg=0 关闭详细日志，只输出结果
    solver = pulp.PULP_CBC_CMD(msg=0)
    prob.solve(solver)

    status_str = pulp.LpStatus[prob.status]

    cut_edges = []
    final_threat_val = -1.0

    if status_str == 'Optimal':
        final_threat_val = pulp.value(F[target_node])
        for u, v, p in edges_list:
            # 如果 x < 0.5 (即为0)，说明被切断
            if pulp.value(x[u, v]) < 0.5:
                cut_edges.append((u, v))

    return {
        'status': status_str,
        'cut_count': len(cut_edges),
        'initial_threat': initial_threat,
        'final_threat': final_threat_val,
        'cut_details': str(cut_edges)
    }


# ==========================================================
# 批量处理框架
# ==========================================================
def get_processed_files(csv_path):
    processed = set()
    if os.path.exists(csv_path):
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['filename']: processed.add(row['filename'])
    return processed


def main():
    headers = [
        'filename', 'nodes', 'edges', 'threshold',
        'initial_threat', 'final_threat',
        'cut_count', 'time_seconds', 'status'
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

    print(f"🚀 MILP 批量求解器启动")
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
                # 加载
                with open(file_path, 'rb') as pf:
                    G = pickle.load(pf)
                nodes = list(G.nodes())
                s_node = 0
                t_node = max(nodes) if nodes else 0

                # 求解
                res = solve_milp_core(G, s_node, t_node, TARGET_THRESHOLD)

                elapsed = time.time() - start_time

                # 写入
                row = {
                    'filename': filename,
                    'nodes': G.number_of_nodes(),
                    'edges': G.number_of_edges(),
                    'threshold': TARGET_THRESHOLD,
                    'initial_threat': f"{res['initial_threat']:.4f}",
                    'final_threat': f"{res['final_threat']:.4f}",
                    'cut_count': res['cut_count'],
                    'time_seconds': f"{elapsed:.4f}",
                    'status': res['status']
                }
                writer.writerow(row)
                f.flush()

                if res['status'] == 'Optimal':
                    print(f"✅ 最优解 (切: {res['cut_count']}, 耗时: {elapsed:.2f}s)")
                elif res['status'] == 'Optimal (No cuts needed)':
                    print(f"✨ 无需切断 (耗时: {elapsed:.2f}s)")
                else:
                    print(f"⚠️  状态: {res['status']}")

            except Exception as e:
                print(f"❌ 失败: {e}")
                err_row = {'filename': filename, 'status': f"Error: {str(e)}"}
                writer.writerow(err_row)
                f.flush()

    print(f"\n🎉 任务完成！结果已保存至 {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
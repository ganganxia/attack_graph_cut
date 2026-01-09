import pulp
import networkx as nx
import os
import pickle


def solve_milp_threat_sum_pulp(file_path, source_node, target_node, threshold):
    """
    使用 PuLP (CBC求解器) 求解最小删边问题。
    不受 Gurobi 试用版 License 的规模限制。
    """
    # ---------------------------------------------------------
    # 1. 读取数据
    # ---------------------------------------------------------
    if not os.path.exists(file_path):
        print(f"[Error] 文件不存在: {file_path}")
        return

    print(f"\n>>> [PuLP] 正在加载图文件: {file_path}")
    try:
        with open(file_path, 'rb') as f:
            G = pickle.load(f)
    except Exception as e:
        print(f"[Error] 读取失败: {e}")
        return

    # ---------------------------------------------------------
    # 2. 预处理: Big-M 计算
    # ---------------------------------------------------------
    print(">>> 正在进行预计算 (Tightened Big-M)...")
    if not nx.is_directed_acyclic_graph(G):
        print("[Error] 图包含环 (Cycle)，无法使用此模型。")
        return

    try:
        topo_order = list(nx.topological_sort(G))
    except nx.NetworkXUnfeasible:
        return

    M_values = {node: 0.0 for node in G.nodes()}
    M_values[source_node] = 1.0

    for u in topo_order:
        if u == source_node: continue
        incoming_val = 0
        for v, _ in G.in_edges(u):
            # 获取概率，兼容 probability 或 weight
            edge_data = G.get_edge_data(v, u)
            p = edge_data.get('probability', edge_data.get('weight', 0.5))
            incoming_val += M_values[v] * p
        M_values[u] = incoming_val

    initial_threat = M_values.get(target_node, 0)
    print(f"    初始 s->t 总威胁水平: {initial_threat:.4f}")

    if initial_threat <= threshold:
        print("    ✅ 初始威胁已低于阈值，无需计算。")
        return

    # ---------------------------------------------------------
    # 3. 建立 PuLP 模型
    # ---------------------------------------------------------
    print(">>> 正在构建 MILP 模型 (PuLP)...")
    prob = pulp.LpProblem("MinCut_ThreatSum", pulp.LpMinimize)

    edges_list = []
    for u, v, data in G.edges(data=True):
        p = data.get('probability', data.get('weight', 0.5))
        edges_list.append((u, v, p))

    # 变量
    x = {}
    y = {}
    F = {}

    for u, v, p in edges_list:
        x[u, v] = pulp.LpVariable(f"x_{u}_{v}", cat='Binary')
        y[u, v] = pulp.LpVariable(f"y_{u}_{v}", lowBound=0)

    for v in G.nodes():
        F[v] = pulp.LpVariable(f"F_{v}", lowBound=0)

    # 目标：最小化删边数
    prob += pulp.lpSum([(1 - x[u, v]) for u, v, _ in edges_list]), "Minimize_Cuts"

    # 约束
    prob += (F[source_node] == 1.0), "Init_Source"

    # 流量守恒
    in_edges_map = {node: [] for node in G.nodes()}
    for u, v, p in edges_list:
        in_edges_map[v].append((u, v, p))

    for v in G.nodes():
        if v == source_node: continue
        if not in_edges_map[v]:
            prob += (F[v] == 0), f"Flow_Zero_{v}"
        else:
            prob += (F[v] == pulp.lpSum([p * y[u, v] for u, v, p in in_edges_map[v]])), f"Flow_{v}"

    # McCormick 线性化 (带 Big-M)
    for u, v, p in edges_list:
        M_u = M_values[u]
        prob += (y[u, v] <= F[u])
        prob += (y[u, v] <= M_u * x[u, v])
        prob += (y[u, v] >= F[u] - M_u * (1 - x[u, v]))

    prob += (F[target_node] <= threshold), "Threat_Threshold"

    # ---------------------------------------------------------
    # 4. 求解
    # ---------------------------------------------------------
    print(">>> 调用 CBC 求解器...")
    # msg=1 开启日志，可以看到求解进度
    solver = pulp.PULP_CBC_CMD(msg=1)
    prob.solve(solver)

    # ---------------------------------------------------------
    # 5. 输出结果
    # ---------------------------------------------------------
    status = pulp.LpStatus[prob.status]
    print(f"\n求解状态: {status}")

    if status == 'Optimal':
        cut_edges = []
        print("\n--- 建议删除的边 ---")
        for u, v, p in edges_list:
            if pulp.value(x[u, v]) < 0.5:
                cut_edges.append((u, v))
                print(f"断开: {u} -> {v} (概率: {p:.4f})")

        print("-" * 30)
        print(f"总计切断: {len(cut_edges)} 条")
        print(f"最终威胁水平: {pulp.value(F[target_node]):.4f} (<= {threshold})")
    else:
        print("未能找到可行解。")


# =========================================================
# 主程序入口
# =========================================================
if __name__ == "__main__":
    DATA_DIR = "../data"  # 你的数据文件夹路径
    TARGET_NODES = 50
    TARGET_EDGES = 500
    TARGET_INDEX = 0
    file_name = f"{TARGET_NODES}_{TARGET_EDGES}_{TARGET_INDEX}.pkl"
    full_path = os.path.join(DATA_DIR, file_name)

    # 这里的读取仅为了获取 ID
    try:
        with open(full_path, 'rb') as f:
            temp_G = pickle.load(f)
    except:
        exit()

    max_id = max(temp_G.nodes())
    SOURCE_NODE = 0
    TARGET_NODE = max_id
    THRESHOLD = 5

    solve_milp_threat_sum_pulp(full_path, SOURCE_NODE, TARGET_NODE, THRESHOLD)
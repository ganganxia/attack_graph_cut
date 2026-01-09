import networkx as nx
import os
import pickle


def solve_greedy_threat_reduction(file_path, s, t, threshold):
    """
    贪心算法求解最小删边问题 (修复版)。
    使用 predecessors/successors 替代 edges 遍历，避免解包错误。
    """
    # --- 1. 读取数据 ---
    if not os.path.exists(file_path):
        print(f"[Error] 文件不存在: {file_path}")
        return

    print(f"\n>>> [Greedy] 正在加载图文件: {os.path.basename(file_path)}")
    try:
        with open(file_path, 'rb') as f:
            G_original = pickle.load(f)
    except Exception as e:
        print(f"[Error] 读取失败: {e}")
        return

    # 创建副本
    G = G_original.copy()
    print(f"    图规模: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边")

    # --- 2. 贪心迭代循环 ---
    cut_edges = []
    iteration = 0

    while True:
        iteration += 1

        # A. 检查 DAG 拓扑序
        if not nx.is_directed_acyclic_graph(G):
            print("[Error] 图中检测到环，无法进行路径求和计算。")
            return

        topo_order = list(nx.topological_sort(G))

        # B. 前向 DP: 计算 F(u)
        F = {node: 0.0 for node in G.nodes()}
        F[s] = 1.0

        for u in topo_order:
            if u == s: continue
            incoming_threat = 0.0
            # --- 修改点 1: 使用 predecessors 避免解包错误 ---
            for v in G.predecessors(u):
                edge_data = G.get_edge_data(v, u)
                if edge_data is None: continue  # 防御性编程

                p = edge_data.get('probability', edge_data.get('weight', 0.5))
                incoming_threat += F[v] * p
            F[u] = incoming_threat

        current_threat = F.get(t, 0.0)

        # C. 检查阈值
        if iteration == 1 or len(cut_edges) % 1 == 0:
            print(f"    [Iter {iteration}] 当前总威胁: {current_threat:,.4f} (目标: {threshold})")

        if current_threat <= threshold:
            print("\n    ✅ 成功达成目标！")
            break

        # D. 后向 DP: 计算 B(v)
        B = {node: 0.0 for node in G.nodes()}
        B[t] = 1.0

        for u in reversed(topo_order):
            if u == t: continue
            outgoing_threat = 0.0
            # --- 修改点 2: 使用 successors 避免解包错误 ---
            for v in G.successors(u):
                edge_data = G.get_edge_data(u, v)
                if edge_data is None: continue  # 防御性编程

                p = edge_data.get('probability', edge_data.get('weight', 0.5))
                outgoing_threat += p * B[v]
            B[u] = outgoing_threat

        # E. 计算边贡献并寻找最大者
        best_edge = None
        max_contribution = -1.0

        # 遍历所有边寻找关键边
        for u, v, data in G.edges(data=True):
            p = data.get('probability', data.get('weight', 0.5))

            # 核心公式: 前向威胁 * 边概率 * 后向传导
            contrib = F[u] * p * B[v]

            if contrib > max_contribution:
                max_contribution = contrib
                best_edge = (u, v)

        # F. 执行切断
        if best_edge:
            u, v = best_edge
            p_val = G[u][v].get('probability', G[u][v].get('weight', 0.5))

            cut_edges.append(best_edge)
            G.remove_edge(u, v)
            print(f"       🔪 切断: {u}->{v} (p={p_val:.2f}) | 贡献值: {max_contribution:,.4f}")
        else:
            print("    [Warning] 无法找到可降低威胁的边（可能图已断开）。")
            break

    # --- 3. 输出结果 ---
    print("\n" + "=" * 40)
    print("           贪心算法结果报告")
    print("=" * 40)
    print(f"总计切断边数: {len(cut_edges)}")
    print(f"最终威胁水平: {current_threat:,.4f} (<= {threshold})")
    print("-" * 40)

    return cut_edges


# =========================================================
# 主程序入口
# =========================================================
if __name__ == "__main__":
    DATA_DIR = "../data"

    # ================= 配置区域 =================
    # 修改这里的参数来选择文件
    TARGET_NODES = 50
    TARGET_EDGES = 500
    TARGET_INDEX = 4

    TARGET_THRESHOLD = 5
    # ===========================================

    file_name = f"{TARGET_NODES}_{TARGET_EDGES}_{TARGET_INDEX}.pkl"
    full_path = os.path.join(DATA_DIR, file_name)

    if os.path.exists(full_path):
        try:
            with open(full_path, 'rb') as f:
                temp_G = pickle.load(f)
            nodes = list(temp_G.nodes())
            s_node = 0
            t_node = max(nodes) if nodes else 0

            solve_greedy_threat_reduction(full_path, s_node, t_node, TARGET_THRESHOLD)

        except Exception as e:
            print(f"运行出错: {e}")
            import traceback

            traceback.print_exc()  # 打印完整报错信息方便调试
    else:
        print(f"❌ 找不到文件: {file_name}")
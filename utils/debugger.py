import os
import pickle
import networkx as nx


def analyze_graph_metrics(file_path):
    """
    只计算图的统计指标：总威胁值、总路径数
    """
    # -------------------------------------------------
    # 1. 加载图
    # -------------------------------------------------
    if not os.path.exists(file_path):
        print(f"[Error] 文件不存在: {file_path}")
        return

    print(f"\n>>> 正在分析文件: {file_path}")
    try:
        with open(file_path, 'rb') as f:
            G = pickle.load(f)
    except Exception as e:
        print(f"[Error] 读取失败: {e}")
        return

    # -------------------------------------------------
    # 2. 确定源点和终点
    # -------------------------------------------------
    # 假设源点是 0 (或 's')，终点是 ID 最大的节点
    # 你可以根据实际情况修改这里的逻辑
    nodes = list(G.nodes())
    nodes.sort()  # 确保有序

    # 尝试自动识别
    if 0 in nodes:
        s = 0
    elif 's' in nodes:
        s = 's'
    else:
        s = nodes[0]  # 默认取第一个

    # 默认取最后一个作为终点
    t = nodes[-1]

    print(f"    图规模: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边")
    print(f"    源点 (s): {s}")
    print(f"    终点 (t): {t}")

    # -------------------------------------------------
    # 3. 核心计算 (动态规划)
    # -------------------------------------------------
    if not nx.is_directed_acyclic_graph(G):
        print("    [警告] 图中检测到环 (Cycle)！路径统计可能为无穷大。")
        print("    尝试仅在拓扑排序允许的子图上计算...")
        # 如果有环，通常意味着数据生成有问题，或者需要用稍微不同的方式遍历
        # 这里为了Debug，我们尝试强制按拓扑序（可能会报错）
        try:
            topo_order = list(nx.topological_sort(G))
        except:
            print("    [Error] 无法生成拓扑排序，无法计算 DAG 指标。")
            return
    else:
        topo_order = list(nx.topological_sort(G))

    # 初始化 DP 表
    # threat_sum[u]: 从 s 到 u 的累积威胁值
    # path_count[u]: 从 s 到 u 的路径总数量
    threat_sum = {n: 0.0 for n in nodes}
    path_count = {n: 0 for n in nodes}

    threat_sum[s] = 1.0
    path_count[s] = 1

    # 按拓扑序遍历
    for u in topo_order:
        # 如果当前节点不可达，直接跳过
        if path_count[u] == 0:
            continue

        # 向后传播到邻居 v
        for v in G.successors(u):
            # 获取边 u->v 的概率
            edge_data = G.get_edge_data(u, v)
            # 兼容各种概率字段名
            p = edge_data.get('probability', edge_data.get('weight', edge_data.get('p_e', 0.5)))

            # 核心递推公式
            threat_sum[v] += threat_sum[u] * p
            path_count[v] += path_count[u]

    # -------------------------------------------------
    # 4. 输出结果
    # -------------------------------------------------
    final_threat = threat_sum.get(t, 0.0)
    final_paths = path_count.get(t, 0)

    print("-" * 40)
    print("           DEBUG 分析结果")
    print("-" * 40)
    print(f"1. 总路径数量 (Path Count): {final_paths:,}")
    print(f"2. 总威胁水平 (Threat Sum): {final_threat:,.4f}")

    if final_paths > 0:
        avg_prob = final_threat / final_paths
        print(f"3. 平均每条路径的攻击概率:  {avg_prob:.6f}")
        print(f"   (即: {final_threat:.2f} / {final_paths} ≈ {avg_prob})")
    else:
        print("3. s 无法到达 t")

    print("-" * 40)

    if final_paths > 100000:
        print("💡 结论: 路径数量巨大（组合爆炸），因此威胁值累加后很高是正常的。")


# =========================================================
# 主程序入口
# =========================================================
if __name__ == "__main__":
    DATA_DIR = "../data"  # 你的数据文件夹路径
    TARGET_NODES = 70
    TARGET_EDGES = 700
    TARGET_INDEX = 0
    file_name = f"{TARGET_NODES}_{TARGET_EDGES}_{TARGET_INDEX}.pkl"
    full_path = os.path.join(DATA_DIR, file_name)
    # 自动寻找最新的 .pkl 文件
    target_file = None
    if os.path.exists(DATA_DIR):
            analyze_graph_metrics(full_path)
    else:
        print(f"文件夹 {DATA_DIR} 不存在")
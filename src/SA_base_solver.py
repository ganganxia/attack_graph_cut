import random
import networkx as nx
import os
import pickle

import numpy as np
from matplotlib import pyplot as plt


def Achieve_threshold(G, s, t, edge_mask, TARGET_THRESHOLD):
    """
    计算从 s 到 t 的路径和 F(t)。

    参数:
    - G: networkx.DiGraph, 边属性中必须包含 'probability'
    - s: 起点 node ID
    - t: 终点 node ID
    - edge_mask: list or array, 长度等于 G.edges(), 1表示保留, 0表示切除
    """

    # 1. 【关键】将布尔数组映射为"保留边"的集合，方便 O(1) 查询
    # 注意：必须保证 edge_mask 的顺序与 list(G.edges()) 完全一致
    ordered_edges = list(G.edges())
    if len(ordered_edges) != len(edge_mask):
        raise ValueError("边掩码长度与图的边数不一致！")

    active_edges = set()
    for idx, is_kept in enumerate(edge_mask):
        if is_kept == 0:
            # 存入 (u, v) 元组
            active_edges.add(ordered_edges[idx])

    # 2. 初始化 DP 表 (F 字典)
    # F[node] 对应公式中的 F(v)
    F = {node: 0.0 for node in G.nodes()}
    F[s] = 1.0  # 公式: F(s) = 1

    # 3. 获取拓扑排序序列
    # 只有 DAG 才能拓扑排序，如果报错说明图里有环
    try:
        topo_order = list(nx.topological_sort(G))
    except nx.NetworkXUnfeasible:
        raise ValueError("图包含环，无法应用此 DP 方法 (非 DAG)。")

    # 4. 按照拓扑顺序进行 DP 计算
    for v in topo_order:
        # 如果 v 是起点之前或者无法到达的点，F[v] 会保持 0，可以直接跳过计算以加速
        # 但为了严谨对应公式，我们对所有点执行逻辑
        if v == s:
            continue

        # 查找所有指向 v 的前驱节点 u (即 u -> v)
        # 公式: F(v) = sum( F(u) * p_uv * x_uv )
        sum_val = 0.0
        for u in G.predecessors(v):
            # 检查 x_uv: 边 (u, v) 是否被保留
            if (u, v) in active_edges:
                # 获取 p_uv
                p_uv = G[u][v].get('probability', 1.0)  # 默认为1，以防未设置

                # 累加
                sum_val += F[u] * p_uv

        F[v] = sum_val

    # 5. 返回终点 t 的计算结果
    return F[t] <= TARGET_THRESHOLD

def SA_GPU_base_solver(file_path,s_node,t_node,TARGET_THRESHOLD):
    # --- 1. 读取数据 ---
    if not os.path.exists(file_path):
        print(f"[Error] 文件不存在: {file_path}")
        return

    print(f"\n>>> [SA] 正在加载图文件: {os.path.basename(file_path)}")
    try:
        with open(file_path, 'rb') as f:
            G_original = pickle.load(f)
    except Exception as e:
        print(f"[Error] 读取失败: {e}")
        return

    # 创建副本
    G = G_original.copy()
    print(f"    图规模: {G.number_of_nodes()} 节点, {G.number_of_edges()} 边")
    max_edges_nums = G.number_of_edges()

    #energy
    #如果切的不够能量直接飙到最大
    #如果切够了切多少能量就是多少
    T = 1000
    T_end = 1e-3

    edge_selection = [random.randint(0, 1) for _ in range(max_edges_nums)]
    if Achieve_threshold(G, s_node, t_node, edge_selection, TARGET_THRESHOLD):
        best_energy = edge_selection.count(1)
        best_ans = edge_selection
    else:
        best_energy = max_edges_nums
        best_ans = edge_selection
    fp = 0.3
    min_cut = 0.001
    idx = 0

    hist_idx = []
    hist_energy = []


    while T > T_end:
        #print(666)
        idx += 1
        hist_idx.append(idx)
        temp_ans = []
        temp_energy = []
        fp = 0.3
        while(fp>0):
            #print(777)
            temp_spin = best_ans.copy()
            temp_spin = [1 - x if random.random() < fp else x for x in temp_spin]
            temp_ans.append(temp_spin)
            if Achieve_threshold(G, s_node, t_node, temp_spin, TARGET_THRESHOLD):
                temp_energy.append(temp_spin.count(1))
            else:
                temp_energy.append(max_edges_nums)

            fp -= min_cut

        min_index = np.argmin(temp_energy)
        candidate_energy = temp_energy[min_index]
        candidate_ans = temp_ans[min_index]

        # --- 修复 2: 标准的 SA 接受准则 ---
        # delta_E = 新能量 - 旧能量
        delta_E = candidate_energy - best_energy

        # 1. 如果新能量更低 (变好了)，直接接受
        if delta_E < 0:
            best_energy = candidate_energy
            best_ans = candidate_ans
            print(f"Iter {idx}: Improved -> {best_energy}")
        # 2. 如果新能量更高 (变差了)，以概率 exp(-delta_E / T) 接受
        else:
            prob = np.exp(-delta_E / T)
            if random.random() < prob:
                best_energy = candidate_energy
                best_ans = candidate_ans
                # print(f"Iter {idx}: Accepted worse -> {best_energy}")

        hist_energy.append(best_energy)
        T = T * 0.99

    plt.figure(figsize=(10, 6))  # 设置画布大小 (宽, 高)

    # 绘制折线图
    # marker='o' 表示显示数据点，linestyle='-' 表示连线
    plt.plot(hist_idx, hist_energy, marker='o', linestyle='-', color='b', label='Energy')

    # 添加标题和坐标轴标签
    plt.title('Energy vs Index Curve')
    plt.xlabel('Index')
    plt.ylabel('Energy')

    # 添加网格，方便查看数值
    plt.grid(True, linestyle='--', alpha=0.6)

    # 显示图例
    plt.legend()

    # 显示图片
    plt.show()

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

            SA_GPU_base_solver(full_path, s_node, t_node, TARGET_THRESHOLD)

        except Exception as e:
            print(f"运行出错: {e}")
            import traceback

            traceback.print_exc()  # 打印完整报错信息方便调试
    else:
        print(f"❌ 找不到文件: {file_name}")
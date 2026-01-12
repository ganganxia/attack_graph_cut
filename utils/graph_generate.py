import os
import random
import pickle
import re
import networkx as nx


def get_next_k(data_dir, num_nodes, num_edges):
    """
    检查 data 文件夹，找到当前节点数和边数下的最大 k 值，并返回 k+1。
    """
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        return 0

    # 正则表达式匹配文件名： 节点数_边数_k.pkl
    pattern = re.compile(rf"^{num_nodes}_{num_edges}_(\d+)\.pkl$")

    max_k = -1
    for filename in os.listdir(data_dir):
        match = pattern.match(filename)
        if match:
            k = int(match.group(1))
            if k > max_k:
                max_k = k

    return max_k + 1


def generate_random_bag_method_b(num_nodes, num_edges, data_dir="../data"):
    """
    使用方法 B（两阶段填充法）生成随机 DAG (贝叶斯攻击图)。

    参数:
    - num_nodes: 节点数量 (N)
    - num_edges: 边数量 (M)
    - data_dir: 保存文件夹路径
    """

    # 1. 参数校验
    max_possible_edges = num_nodes * (num_nodes - 1) // 2
    if num_edges < num_nodes - 1:
        raise ValueError(f"边数太少，无法保证连通性。最少需要 {num_nodes - 1} 条边。")
    if num_edges > max_possible_edges:
        raise ValueError(f"边数超出最大限制。{num_nodes} 个节点最多只能有 {max_possible_edges} 条边。")

    # 初始化有向图
    G = nx.DiGraph()
    G.add_nodes_from(range(num_nodes))

    # 用于记录已存在的边，防止重复
    existing_edges = set()
    edges_nums = 0
    # ---------------------------------------------------------
    # 阶段一：保底连接 (Backbone Connection)
    # 强制每个节点（除了节点0）至少有一个来自 ID 更小的节点的入边。
    # 这保证了图是连通的，且没有孤岛。
    # ---------------------------------------------------------
    print(f"正在生成基础骨架 (Stage 1)...")
    for i in range(1, num_nodes):
        # 拓扑序约束：只能从 0 到 i-1 中选父节点，天然保证 DAG (无环)
        u = random.randint(0, i - 1)
        v = i

        # 生成概率属性 (0, 1]
        prob = 1.0 - random.random()  # 结果范围 (0.0, 1.0]
        if prob <= 0: prob = 0.0001  # 兜底防止极小概率的0

        G.add_edge(u, v, probability=prob, id=edges_nums)
        edges_nums += 1
        existing_edges.add((u, v))

    # ---------------------------------------------------------
    # 阶段二：随机填充 (Random Filling)
    # 随机添加剩余的边，直到达到目标数量 num_edges
    # ---------------------------------------------------------
    edges_needed = num_edges - (num_nodes - 1)
    print(f"正在填充剩余 {edges_needed} 条边 (Stage 2)...")

    while edges_needed > 0:
        # 随机选择两个节点 u, v
        u = random.randint(0, num_nodes - 2)
        v = random.randint(u + 1, num_nodes - 1)

        # 检查边是否已存在
        # 注意：因为我们始终确信 u < v，所以不需要检查是否形成环
        if (u, v) not in existing_edges:
            # 生成概率属性 (0, 1]
            prob = 1.0 - random.random()
            if prob <= 0: prob = 0.0001

            G.add_edge(u, v, probability=prob, id=edges_nums)
            edges_nums += 1
            existing_edges.add((u, v))
            edges_needed -= 1

    # ---------------------------------------------------------
    # 保存文件
    # ---------------------------------------------------------
    k = get_next_k(data_dir, num_nodes, num_edges)
    filename = f"{num_nodes}_{num_edges}_{k}.pkl"
    filepath = os.path.join(data_dir, filename)

    try:
        with open(filepath, 'wb') as f:
            pickle.dump(G, f)
        print(f"成功保存图文件: {filepath}")
        return filepath
    except Exception as e:
        print(f"保存文件失败: {e}")
        return None


# ==========================================
if __name__ == "__main__":
    # --- 配置区域 ---
    N = 100  # 节点数
    M = 400 # 边数
    BATCH_SIZE = 20  # <--- 在这里控制一次生成的数量
    DATA_DIR = "../data_3"
    # ---------------

    print(f"开始批量生成任务：目标 {BATCH_SIZE} 个图 (N={N}, M={M})...\n")

    generated_files = []

    for i in range(BATCH_SIZE):
        file_path = generate_random_bag_method_b(N, M, data_dir=DATA_DIR)
        if file_path:
            generated_files.append(file_path)

    print(f"\n批量生成结束。共成功生成 {len(generated_files)} 个文件。")

    # 验证最后一个生成的文件（可选）
    if generated_files:
        last_file = generated_files[-1]
        print(f"\n--- 抽样验证 ({os.path.basename(last_file)}) ---")
        try:
            with open(last_file, 'rb') as f:
                G = pickle.load(f)
                print(f"节点数: {G.number_of_nodes()}")
                print(f"边数: {G.number_of_edges()}")
                print(f"DAG检测: {nx.is_directed_acyclic_graph(G)}")
        except Exception as e:
            print(f"验证失败: {e}")
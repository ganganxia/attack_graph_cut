import os
import pickle
import random
import math
import numpy as np
import networkx as nx
from matplotlib import pyplot as plt
from numba import cuda
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_uniform_float32
import time


# ==========================================================
# 1. CUDA Kernel: 并行化 fp 维度的变异 + 评估
# ==========================================================
@cuda.jit
def gpu_parallel_fp_mutate_evaluate(rng_states,  # 随机状态
                                    d_best_ans,  # 基准解
                                    fp_max,  # 最大翻转率 (如 0.3)
                                    fp_min_cut,  # 翻转率递减步长 (如 0.001)
                                    samples_per_fp,  # 每个 fp 层级生成多少个样本
                                    d_topo_order,  # 图数据...
                                    d_pred_offsets,
                                    d_pred_indices,
                                    d_edge_indices,
                                    d_edge_probs,
                                    s_node, t_node,
                                    threshold,
                                    d_results,  # 输出
                                    d_energies,  # 输出
                                    d_debug_candidates):  # 输出

    # 1. 获取全局线程索引
    idx = cuda.grid(1)

    # 边界检查
    num_total_threads = d_results.shape[0]
    if idx >= num_total_threads:
        return

    # --- 关键逻辑：根据线程 ID 计算当前的 fp ---
    # 我们把线程分成组，每组 group_size = samples_per_fp
    # 第 0 组使用 fp_max
    # 第 1 组使用 fp_max - min_cut
    # ...

    group_idx = idx // samples_per_fp  # 属于第几层 fp

    # 计算当前线程使用的 fp
    current_fp = fp_max - (group_idx * fp_min_cut)

    # 防止 fp 变成负数 (虽然逻辑上外层控制好步数不会负，但加个保险)
    if current_fp < 0.0:
        current_fp = 0.0

    # --- 下面是标准的 变异 & 评估 逻辑 ---

    num_nodes = d_topo_order.shape[0]
    num_edges = d_best_ans.shape[0]
    current_energy = 0

    # 2. 变异 (Mutation)
    for i in range(num_edges):
        val = d_best_ans[i]

        # 只有当 fp > 0 时才尝试翻转，节省随机数生成开销
        if current_fp > 1e-6:
            rand_val = xoroshiro128p_uniform_float32(rng_states, idx)
            if rand_val < current_fp:
                val = 1 - val

        # 存储并统计
        d_debug_candidates[idx, i] = val
        if val == 1:
            current_energy += 1

    # 3. 动态规划计算 F(t)
    # 本地数组 (假设节点数 < 100，根据实际情况调整)
    local_F = cuda.local.array(100, dtype=np.float32)

    for i in range(num_nodes):
        local_F[i] = 0.0
    local_F[s_node] = 1.0

    # 拓扑遍历
    for i in range(num_nodes):
        u = d_topo_order[i]
        if u == s_node: continue

        start = d_pred_offsets[u]
        end = d_pred_offsets[u + 1]

        sum_val = 0.0
        for k in range(start, end):
            prev_node = d_pred_indices[k]
            edge_id = d_edge_indices[k]
            prob = d_edge_probs[k]

            # 读取刚刚生成的解
            if d_debug_candidates[idx, edge_id] == 0:
                sum_val += local_F[prev_node] * prob

        local_F[u] = sum_val

    # 4. 写入结果
    d_results[idx] = (local_F[t_node] <= threshold)
    d_energies[idx] = current_energy


# ==========================================================
# 2. 辅助函数 (保持不变)
# ==========================================================
def graph_to_arrays(G):
    # ... (与之前版本一致，此处省略以节省篇幅，实际运行时请保留) ...
    nodes = list(G.nodes())
    node_map = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)
    ordered_edges = list(G.edges())
    edge_map = {e: i for i, e in enumerate(ordered_edges)}

    pred_offsets = [0] * (n_nodes + 1)
    pred_indices = []
    edge_indices = []
    edge_probs = []

    current_offset = 0
    for i in range(n_nodes):
        u_orig = nodes[i]
        preds = list(G.predecessors(u_orig))
        pred_offsets[i] = current_offset
        for v_orig in preds:
            pred_indices.append(node_map[v_orig])
            edge = (v_orig, u_orig)
            edge_indices.append(edge_map[edge])
            edge_probs.append(G[v_orig][u_orig].get('probability', 1.0))
            current_offset += 1

    pred_offsets[n_nodes] = current_offset
    topo_orig = list(nx.topological_sort(G))
    topo_mapped = [node_map[n] for n in topo_orig]

    return (np.array(topo_mapped, dtype=np.int32),
            np.array(pred_offsets, dtype=np.int32),
            np.array(pred_indices, dtype=np.int32),
            np.array(edge_indices, dtype=np.int32),
            np.array(edge_probs, dtype=np.float32),
            node_map,
            len(ordered_edges))


# ==========================================================
# 3. 终极并行 SA 求解器
# ==========================================================
def SA_Parallel_FP_Solver(file_path, s_orig, t_orig, TARGET_THRESHOLD):
    # --- 1. 读取与预处理 ---
    if not os.path.exists(file_path):
        print(f"File not found.")
        return
    with open(file_path, 'rb') as f:
        G = pickle.load(f)

    (h_topo, h_offsets, h_indices, h_edge_idxs, h_probs, node_map, num_edges) = graph_to_arrays(G)
    s_node = node_map[s_orig]
    t_node = node_map[t_orig]

    # 传数据到 GPU
    d_topo = cuda.to_device(h_topo)
    d_offsets = cuda.to_device(h_offsets)
    d_indices = cuda.to_device(h_indices)
    d_edge_idxs = cuda.to_device(h_edge_idxs)
    d_probs = cuda.to_device(h_probs)

    # --- 2. 配置并行策略 ---
    FP_MAX = 0.3
    FP_MIN_CUT = 0.001  # 步长

    # 计算需要多少个 fp 层级
    # 例如 0.3 / 0.002 = 150 个层级
    NUM_FP_STEPS = int(FP_MAX / FP_MIN_CUT) + 1

    # 每个 fp 层级生成多少个样本 (并行度)
    # 假设每个 fp 尝试 32 种变异
    SAMPLES_PER_FP = 64

    # 总并行线程数
    TOTAL_THREADS = NUM_FP_STEPS * SAMPLES_PER_FP

    print(f"并行策略配置:")
    print(f"  FP Range: {FP_MAX} -> 0 (step {FP_MIN_CUT})")
    print(f"  FP Steps: {NUM_FP_STEPS}")
    print(f"  Samples per FP: {SAMPLES_PER_FP}")
    print(f"  >>> Total Parallel Threads: {TOTAL_THREADS}")

    # CUDA Grid 配置
    TPB = 128
    BPG = (TOTAL_THREADS + TPB - 1) // TPB

    # 初始化 RNG
    print("Initializing RNG states...")
    rng_states = create_xoroshiro128p_states(TOTAL_THREADS, seed=time.time())

    # 预分配显存
    d_results = cuda.device_array(TOTAL_THREADS, dtype=np.bool_)
    d_energies = cuda.device_array(TOTAL_THREADS, dtype=np.int32)
    # 这个矩阵可能比较大，注意显存占用。
    # Size = 300 steps * 64 samples * 500 edges * 4 bytes ≈ 38MB (非常安全)
    d_candidates = cuda.device_array((TOTAL_THREADS, num_edges), dtype=np.int32)

    # 初始解
    best_ans_host = np.ones(num_edges, dtype=np.int32)
    best_energy = num_edges

    T = 1000
    T_end = 1e-3
    hist_energy = []
    iter_count = 0

    start_time = time.time()

    while T > T_end:
        iter_count += 1

        # 1. 拷贝当前最优解到 GPU (极快)
        d_best_ans = cuda.to_device(best_ans_host)

        # 2. 启动核函数：一次性计算所有 fp 情况
        gpu_parallel_fp_mutate_evaluate[BPG, TPB](
            rng_states,
            d_best_ans,
            FP_MAX,
            FP_MIN_CUT,
            SAMPLES_PER_FP,
            d_topo, d_offsets, d_indices, d_edge_idxs, d_probs,
            s_node, t_node, TARGET_THRESHOLD,
            d_results, d_energies, d_candidates
        )
        cuda.synchronize()

        # 3. 取回结果
        results = d_results.copy_to_host()
        energies = d_energies.copy_to_host()

        # 4. 在 CPU 上筛选这几万个结果中的最优值
        # 过滤无效解
        final_energies = np.where(results, energies, 999999)

        min_idx = np.argmin(final_energies)
        candidate_best_energy = final_energies[min_idx]

        # 5. SA 接受准则
        delta = candidate_best_energy - best_energy

        accept = False
        if delta < 0:
            accept = True
            # print(f"Iter {iter_count}: Improved -> {candidate_best_energy}")
        else:
            if np.random.random() < np.exp(-delta / T):
                accept = True

        if accept and candidate_best_energy < 999999:
            best_energy = candidate_best_energy
            # 只有接受时才拷贝回那个具体的解
            best_ans_host = d_candidates[min_idx].copy_to_host()

        hist_energy.append(best_energy)
        T *= 0.99

    print(f"Finished in {time.time() - start_time:.2f}s. Final Energy: {best_energy}")

    plt.plot(hist_energy)
    plt.title("Parallel FP SA Optimization")
    plt.show()


# ==========================================================
if __name__ == "__main__":
    # 请确保这里配置正确
    DATA_DIR = "../data"
    TARGET_NODES = 50
    TARGET_EDGES = 500
    TARGET_INDEX = 5
    TARGET_THRESHOLD = 5

    file_name = f"{TARGET_NODES}_{TARGET_EDGES}_{TARGET_INDEX}.pkl"
    full_path = os.path.join(DATA_DIR, file_name)

    # 如果没数据，生成个随机的跑跑看
    if not os.path.exists(full_path):
        print("Generating random graph for testing...")
        if not os.path.exists(DATA_DIR): os.makedirs(DATA_DIR)
        G = nx.gnp_random_graph(TARGET_NODES, 0.2, directed=True)
        G = nx.DiGraph([(u, v) for (u, v) in G.edges() if u < v])
        for u, v in G.edges(): G[u][v]['probability'] = random.random()
        with open(full_path, 'wb') as f:
            pickle.dump(G, f)

    with open(full_path, 'rb') as f:
        temp_G = pickle.load(f)
    nodes = list(temp_G.nodes())

    # 运行
    SA_Parallel_FP_Solver(full_path, 0, max(nodes), TARGET_THRESHOLD)
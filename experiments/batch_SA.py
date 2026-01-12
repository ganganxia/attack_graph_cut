import os
import pickle
import csv
import time
import re
import numpy as np
import networkx as nx
from numba import cuda
from numba.cuda.random import create_xoroshiro128p_states, xoroshiro128p_uniform_float32

# ================= 配置区域 =================
DATA_DIR = "../data_4"  # 数据文件夹路径
OUTPUT_CSV = "../results_4/sa_gpu_results.csv"  # 结果保存路径
TARGET_THRESHOLD = 0.2  # 目标阈值
FILE_PATTERN = re.compile(r"^\d+_\d+_(\d+)\.pkl$")  # 文件名匹配正则

# SA 参数配置
SA_PARAMS = {
    'T_START': 1000,
    'T_END': 1e-3,
    'COOLING_RATE': 0.99,
    'FP_MAX': 0.3,
    'FP_MIN_CUT': 0.001,
    'SAMPLES_PER_FP': 1024
}


# ===========================================

# ==========================================================
# 1. CUDA Kernel (核心逻辑保持不变)
# ==========================================================
@cuda.jit
def gpu_parallel_fp_mutate_evaluate(rng_states, d_best_ans, fp_max, fp_min_cut,
                                    samples_per_fp, d_topo_order, d_pred_offsets,
                                    d_pred_indices, d_edge_indices, d_edge_probs,
                                    s_node, t_node, threshold, d_results,
                                    d_energies, d_debug_candidates):
    idx = cuda.grid(1)
    if idx >= d_results.shape[0]: return

    # 计算当前线程对应的 fp
    group_idx = idx // samples_per_fp
    current_fp = fp_max - (group_idx * fp_min_cut)
    if current_fp < 0.0: current_fp = 0.0

    num_nodes = d_topo_order.shape[0]
    num_edges = d_best_ans.shape[0]
    current_energy = 0

    # 变异
    for i in range(num_edges):
        val = d_best_ans[i]
        if current_fp > 1e-6:
            rand_val = xoroshiro128p_uniform_float32(rng_states, idx)
            if rand_val < current_fp:
                val = 1 - val

        d_debug_candidates[idx, i] = val
        if val == 1:
            current_energy += 1

    # DP 计算 F(t)
    local_F = cuda.local.array(100, dtype=np.float32)  # 注意：如果是大图需调整100
    for i in range(num_nodes): local_F[i] = 0.0
    local_F[s_node] = 1.0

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
            # 读取生成的解 (0=切断, 1=保留)
            # 原始代码中如果是切断(0)则不加，保留(1)则加。
            # 请注意：原始代码逻辑里 d_debug_candidates 存的是 edge status (1=keep)
            # 下面这行逻辑必须与 Mask 定义一致：
            if d_debug_candidates[idx, edge_id] == 0:
                sum_val += local_F[prev_node] * prob
        local_F[u] = sum_val

    d_results[idx] = (local_F[t_node] <= threshold)
    d_energies[idx] = current_energy


# ==========================================================
# 2. 辅助函数
# ==========================================================
def graph_to_arrays(G):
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
            node_map, len(ordered_edges))


# ==========================================================
# 3. 核心求解逻辑 (适配批量化)
# ==========================================================
def solve_sa_logic(G, s_orig, t_orig, threshold):
    """
    运行单次 GPU SA 求解，返回结果字典
    """
    # 数据转换
    arrays = graph_to_arrays(G)
    (h_topo, h_offsets, h_indices, h_edge_idxs, h_probs, node_map, num_edges) = arrays
    s_node = node_map[s_orig]
    t_node = node_map[t_orig]

    # 传输静态数据至 GPU
    d_topo = cuda.to_device(h_topo)
    d_offsets = cuda.to_device(h_offsets)
    d_indices = cuda.to_device(h_indices)
    d_edge_idxs = cuda.to_device(h_edge_idxs)
    d_probs = cuda.to_device(h_probs)

    # 计算并行参数
    fp_max = SA_PARAMS['FP_MAX']
    fp_min_cut = SA_PARAMS['FP_MIN_CUT']
    samples_per_fp = SA_PARAMS['SAMPLES_PER_FP']

    num_fp_steps = int(fp_max / fp_min_cut) + 1
    total_threads = num_fp_steps * samples_per_fp

    # Kernel Grid 配置
    tpb = 128
    bpg = (total_threads + tpb - 1) // tpb

    # 初始化 RNG
    rng_states = create_xoroshiro128p_states(total_threads, seed=time.time())

    # 显存分配
    d_results = cuda.device_array(total_threads, dtype=np.bool_)
    d_energies = cuda.device_array(total_threads, dtype=np.int32)
    d_candidates = cuda.device_array((total_threads, num_edges), dtype=np.int32)

    # 初始状态
    best_ans_host = np.ones(num_edges, dtype=np.int32)
    best_energy = num_edges  # 初始全保留

    T = SA_PARAMS['T_START']
    T_end = SA_PARAMS['T_END']
    cooling_rate = SA_PARAMS['COOLING_RATE']

    start_time = time.time()

    # --- SA 主循环 ---
    while T > T_end:
        d_best_ans = cuda.to_device(best_ans_host)

        gpu_parallel_fp_mutate_evaluate[bpg, tpb](
            rng_states, d_best_ans, fp_max, fp_min_cut, samples_per_fp,
            d_topo, d_offsets, d_indices, d_edge_idxs, d_probs,
            s_node, t_node, threshold,
            d_results, d_energies, d_candidates
        )
        cuda.synchronize()

        results = d_results.copy_to_host()
        energies = d_energies.copy_to_host()

        # 筛选有效解 (penalty for invalid)
        final_energies = np.where(results, energies, 999999)
        min_idx = np.argmin(final_energies)
        candidate_best_energy = final_energies[min_idx]

        # 接受准则
        delta = candidate_best_energy - best_energy
        accept = False
        if delta < 0:
            accept = True
        else:
            if np.random.random() < np.exp(-delta / T):
                accept = True

        if accept and candidate_best_energy < 999999:
            best_energy = candidate_best_energy
            best_ans_host = d_candidates[min_idx].copy_to_host()

        T *= cooling_rate

    elapsed = time.time() - start_time

    # 返回统计结果
    return {
        'best_energy': int(best_energy),  # 保留边数
        'cut_count': int(num_edges - best_energy),  # 切除边数
        'elapsed': elapsed
    }


# ==========================================================
# 4. 批量处理框架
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
    headers = ['filename', 'nodes', 'edges', 'threshold',
               'final_energy_kept', 'cut_count', 'time_seconds', 'status']

    file_exists = os.path.exists(OUTPUT_CSV)

    if not os.path.exists(DATA_DIR):
        print(f"❌ 错误: 数据目录 {DATA_DIR} 不存在")
        return

    all_files = [f for f in os.listdir(DATA_DIR) if f.endswith('.pkl')]

    # 文件排序
    def sort_key(fname):
        match = FILE_PATTERN.search(fname)
        return int(match.group(1)) if match else -1

    all_files.sort(key=sort_key)

    # 断点续传检查
    processed_files = get_processed_files(OUTPUT_CSV)
    todo_files = [f for f in all_files if f not in processed_files]

    print(f"🚀 GPU SA 批量任务启动")
    print(f"📂 总文件: {len(all_files)} | ⏭️ 跳过: {len(processed_files)} | ⚡ 待办: {len(todo_files)}")
    print(f"⚙️  并行线程数: {(int(SA_PARAMS['FP_MAX'] / SA_PARAMS['FP_MIN_CUT']) + 1) * SA_PARAMS['SAMPLES_PER_FP']}")
    print("=" * 60)

    # 首次运行 Numba 需要编译，会慢一点
    print("(注意: 第一个文件会触发 CUDA JIT 编译，耗时较长，请耐心等待...)\n")

    with open(OUTPUT_CSV, 'a', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        if not file_exists: writer.writeheader()

        for idx, filename in enumerate(todo_files):
            file_path = os.path.join(DATA_DIR, filename)
            print(f"[{idx + 1}/{len(todo_files)}] 处理: {filename} ... ", end="", flush=True)

            try:
                # 加载图
                with open(file_path, 'rb') as pf:
                    G = pickle.load(pf)
                nodes = list(G.nodes())
                s_node = 0
                t_node = max(nodes) if nodes else 0

                # 运行 GPU 求解
                res = solve_sa_logic(G, s_node, t_node, TARGET_THRESHOLD)

                # 写入 CSV
                row = {
                    'filename': filename,
                    'nodes': G.number_of_nodes(),
                    'edges': G.number_of_edges(),
                    'threshold': TARGET_THRESHOLD,
                    'final_energy_kept': res['best_energy'],
                    'cut_count': res['cut_count'],
                    'time_seconds': f"{res['elapsed']:.4f}",
                    'status': 'Success'
                }
                writer.writerow(row)
                f.flush()

                print(f"✅ 完成 (保留: {res['best_energy']}, 切除: {res['cut_count']}, 耗时: {res['elapsed']:.2f}s)")

            except Exception as e:
                print(f"❌ 失败: {e}")
                err_row = {'filename': filename, 'status': f"Error: {str(e)}"}
                writer.writerow(err_row)
                f.flush()
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()
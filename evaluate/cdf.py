# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ================== 1. 字体与绘图风格设置 ==================
# 保持原有的论文级绘图风格
mpl.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 20,
    "axes.unicode_minus": False,  # 负号正常显示
    "pdf.fonttype": 42,  # 保证导出 PDF 字体可编辑
    "ps.fonttype": 42,
})


# ================== 2. 配色系统 (核心修复部分) ==================
def hsl_to_rgb(h, s, l):
    """将 HSL 颜色转换为 RGB"""

    def hue_to_rgb(p, q, t):
        if t < 0: t += 1
        if t > 1: t -= 1
        if t < 1 / 6: return p + (q - p) * 6 * t
        if t < 1 / 2: return q
        if t < 2 / 3: return p + (q - p) * (2 / 3 - t) * 6
        return p

    if s == 0:
        r = g = b = l
    else:
        q = l + s - l * s if l < 0.5 else l + s * (1 - l)
        p = 2 * l - q
        r = hue_to_rgb(p, q, h + 1 / 3)
        g = hue_to_rgb(p, q, h)
        b = hue_to_rgb(p, q, h - 1 / 3)
    return r, g, b


# 【修复点】：扩展基础色相列表，确保 4 条及以上的线颜色不同
# 顺序：蓝, 青, 橙红, 绿, 紫, 黄
base_hues = [0.65, 0.52, 0.05, 0.33, 0.8, 0.15]
s_base, l_base = 0.6, 0.70

# 【修复点】：去掉了 [:3]，现在会生成所有定义的颜色
line_colors_rgb_base = [hsl_to_rgb(h, s_base + 0.1, 0.55) for h in base_hues]


def get_series_color(k: int):
    """根据索引 k 返回颜色，支持无限循环"""
    # 1. 如果在基础色范围内，直接取
    if k < len(line_colors_rgb_base):
        return line_colors_rgb_base[k]

    # 2. 如果超过基础色数量，循环使用色相，但调整亮度以示区别
    cycle_idx = k % len(base_hues)
    cycle_round = k // len(base_hues)

    hue = base_hues[cycle_idx]
    # 奇数轮次变暗，偶数轮次变亮
    alt_l = 0.45 if cycle_round % 2 == 1 else 0.65

    return hsl_to_rgb(hue, s_base + 0.05, alt_l)


# ================== 3. 读取数据 ==================
# 确保当前目录下有 CDF.xlsx 文件
try:
    df = pd.read_excel("CDF.xlsx")
except FileNotFoundError:
    print("错误：找不到 CDF.xlsx 文件，请检查路径。")
    exit()

# 筛选数值列
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if not num_cols:
    raise ValueError("CDF.xlsx 中未找到数值型列。")

# ================== 4. 计算并绘制 ECDF ==================
fig, ax = plt.subplots(figsize=(10, 6.5))


def ecdf(y: np.ndarray):
    """计算累积分布函数 (CDF)"""
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]  # 去除空值
    if y.size == 0:
        return np.array([]), np.array([])
    x = np.sort(y)
    n = x.size
    F = np.arange(1, n + 1, dtype=float) / n
    return x, F


# 循环绘制每一列数据的 CDF
for i, col in enumerate(num_cols):
    x, F = ecdf(df[col].values)
    if x.size == 0:
        continue

    ax.plot(
        x, F,
        drawstyle='steps-post',  # 阶梯状 CDF
        linewidth=2,
        marker=None,
        color=get_series_color(i),  # 使用修复后的颜色函数
        label=str(col),
    )

# ================== 5. 图表修饰 ==================
ax.set_xlabel("Cut")
ax.set_ylabel("CDF")
ax.set_ylim(0, 1)
# 添加网格
ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.5)

# ================== 6. 图例布局 (底部居中) ==================
handles, labels = ax.get_legend_handles_labels()
if labels:
    # 自动计算列数，如果项太多则分两行
    ncol = int(np.ceil(len(labels) / 2)) if len(labels) > 3 else len(labels)
    ax.legend(
        handles=handles, labels=labels,
        loc='upper center',
        bbox_to_anchor=(0.5, -0.15),  # 放置在 X 轴下方
        ncol=ncol,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.8,
        handletextpad=0.6,
        labelspacing=0.4
    )
    # 调整底部边距以容纳图例
    fig.subplots_adjust(left=0.12, right=0.95, top=0.95, bottom=0.25)
else:
    fig.subplots_adjust(left=0.12, right=0.95, top=0.95, bottom=0.15)

# ================== 7. 显示与保存 ==================
# plt.savefig("CDF_Result.pdf", format='pdf', bbox_inches='tight') # 如需保存 PDF 取消注释
plt.show()
plt.close(fig)
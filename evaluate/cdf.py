# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ================== 字体（与之前一致风格，可按需改） ==================
mpl.rcParams.update({
    "font.size": 20,
    "axes.titlesize": 20,
    "axes.labelsize": 20,
    "xtick.labelsize": 15,
    "ytick.labelsize": 15,
    "legend.fontsize": 20,
    "axes.unicode_minus": False,  # 负号正常显示
    "pdf.fonttype": 42, "ps.fonttype": 42,
})

# ================== 你的配色：HSL -> RGB ==================
def hsl_to_rgb(h, s, l):
    def hue_to_rgb(p, q, t):
        if t < 0: t += 1
        if t > 1: t -= 1
        if t < 1/6: return p + (q - p) * 6 * t
        if t < 1/2: return q
        if t < 2/3: return p + (q - p) * (2/3 - t) * 6
        return p
    if s == 0:
        r = g = b = l
    else:
        q = l + s - l*s if l < 0.5 else l + s*(1-l)
        p = 2*l - q
        r = hue_to_rgb(p, q, h + 1/3)
        g = hue_to_rgb(p, q, h)
        b = hue_to_rgb(p, q, h - 1/3)
    return r, g, b

# 折线图用过的配色：前三条
base_hues = [0.65, 0.52, 0.05, 0.33]  # 蓝、青、绿、黄绿
s, l = 0.6, 0.70
line_colors_rgb_base = [hsl_to_rgb(h, s+0.1, 0.55) for h in base_hues[:3]]

def get_series_color(k: int):
    """第 k 条曲线（从 0 起）给颜色：前 3 条和折线一致；更多则循环色相并微调明度"""
    if k < len(line_colors_rgb_base):
        return line_colors_rgb_base[k]
    # 超过3条：循环 base_hues，并在两档明度间切换
    hue = base_hues[(k - 3) % len(base_hues)]
    alt_l = 0.50 if ((k - 3) // len(base_hues)) % 2 == 0 else 0.65
    return hsl_to_rgb(hue, s+0.05, alt_l)

# ================== 读取数据 ==================
# 假设每个数值列代表一个样本集合，需要各画一条CDF
df = pd.read_excel("CDF.xlsx")

# 只取数值型列；如果某列是字符串但实际是数字，可自行转换：df[col] = pd.to_numeric(df[col], errors='coerce')
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if not num_cols:
    raise ValueError("CDF.xlsx 中未找到数值型列。请确保至少有一列为数值数据。")

# ================== 计算并绘制 ECDF ==================
fig, ax = plt.subplots(figsize=(10, 6.5))

def ecdf(y: np.ndarray):
    """返回 (x_sorted, F(x))，忽略 NaN"""
    y = np.asarray(y, dtype=float)
    y = y[~np.isnan(y)]
    if y.size == 0:
        return np.array([]), np.array([])
    x = np.sort(y)
    n = x.size
    F = np.arange(1, n+1, dtype=float) / n
    return x, F

for i, col in enumerate(num_cols):
    x, F = ecdf(df[col].values)
    if x.size == 0:
        continue
    ax.plot(
        x, F,
        drawstyle='steps-post',      # CDF 常用阶梯线
        linewidth=2,
        marker=None,
        color=get_series_color(i),
        label=str(col),
    )

# 轴/网格/范围
ax.set_xlabel("Normalized Attack Cost")
ax.set_ylabel("CDF")
ax.set_ylim(0, 1)
ax.grid(True, linestyle='--', linewidth=0.6, alpha=0.5)


# ======= 底部图例（若项多自动两行）=======
handles, labels = ax.get_legend_handles_labels()
if labels:
    import numpy as np
    ncol = int(np.ceil(len(labels) / 2)) if len(labels) > 3 else len(labels)
    ax.legend(
        handles=handles, labels=labels,
        loc='upper center', bbox_to_anchor=(0.4, -0.14),
        ncol=ncol, frameon=False,
        columnspacing=1.2, handlelength=1.8, handletextpad=0.6, labelspacing=0.4
    )
    fig.subplots_adjust(left=0.09, right=0.99, top=0.98, bottom=0.2)
else:
    fig.subplots_adjust(left=0.12, right=0.98, top=0.92, bottom=0.18)

plt.show()

# ======= 保存（建议 PDF；不加 bbox_inches 避免布局冲突）=======
fig.canvas.draw()
#fig.savefig("cdf.pdf")
# fig.savefig("cdf_plot.png", dpi=300)  # 如需位图
plt.close(fig)

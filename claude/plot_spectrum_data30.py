import csv
import numpy as np
from scipy.signal import savgol_filter
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
from matplotlib.ticker import MultipleLocator

# 读取
csv_path = r"e:\claude\jour\26 06 06\spectrum_data30.0.csv"
wl_raw, i_raw = [], []
with open(csv_path) as f:
    next(f)
    for row in csv.reader(f):
        wl_raw.append(float(row[0]))
        i_raw.append(float(row[1]))
wl_raw = np.array(wl_raw)
i_raw = np.array(i_raw)

# 找扫描边界
edges = [0]
for j in range(1, len(wl_raw)):
    if wl_raw[j] < wl_raw[j-1]:
        edges.append(j)
edges.append(len(wl_raw))
n_scans = len(edges) - 1
pts = edges[1] - edges[0]
d_wl = wl_raw[1] - wl_raw[0]

wl = wl_raw[:pts]
avg = np.zeros(pts)
for j in range(n_scans):
    avg += i_raw[edges[j]:edges[j+1]]
avg /= n_scans

print(f"扫描次数: {n_scans}, 每次点数: {pts}")
print(f"波长: {wl[0]:.2f} ~ {wl[-1]:.2f} nm, 步进: {d_wl*1000:.0f} pm")
print(f"强度: {avg.min():.2f} ~ {avg.max():.2f} dBm")

# ===== 图1: 单次扫描 vs 100次平均 =====
fig1, ax1 = plt.subplots(figsize=(15, 5.5))
ax1.plot(wl, i_raw[:pts], linewidth=0.5, color='gray', alpha=0.5, label='第1次扫描（原始）')
ax1.plot(wl, avg, linewidth=1.5, color='#d62728', label='100次平均')
ax1.fill_between(wl, avg - i_raw[edges[0]:edges[1]].std(), avg + i_raw[edges[0]:edges[1]].std(),
                 alpha=0.15, color='#d62728', label='±1σ 标准差范围')
ax1.set_xlabel("波长 (nm)", fontsize=12)
ax1.set_ylabel("强度 (dBm)", fontsize=12)
ax1.set_title("光谱数据（有真实噪声）", fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.xaxis.set_major_locator(MultipleLocator(2))
fig1.tight_layout()
fig1.savefig(r"e:\claude\jour\26 06 06\spectrum_data30_overview.png", dpi=200)
print("已保存: spectrum_data30_overview.png")

# ===== 图2: 不同温度下的光谱对比 =====
fig2, ax2 = plt.subplots(figsize=(15, 5.5))
colors = plt.cm.viridis(np.linspace(0.1, 0.9, 10))
step = 10
for j in range(0, n_scans, step):
    label = f'扫描 {j+1}' if j in [0, 49, 99] else None
    ax2.plot(wl, i_raw[edges[j]:edges[j+1]], linewidth=0.4, color=colors[j//step], alpha=0.7, label=label)
ax2.plot(wl, avg, linewidth=2.0, color='black', label='100次平均', zorder=10)
ax2.set_xlabel("波长 (nm)", fontsize=12)
ax2.set_ylabel("强度 (dBm)", fontsize=12)
ax2.set_title("10次扫描叠加（间隔=10）", fontsize=14, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.xaxis.set_major_locator(MultipleLocator(2))
fig2.tight_layout()
fig2.savefig(r"e:\claude\jour\26 06 06\spectrum_data30_overlay.png", dpi=200)
print("已保存: spectrum_data30_overlay.png")

# ===== 图3: 瀑布图 =====
fig3, ax3 = plt.subplots(figsize=(15, 6))
matrix = np.zeros((n_scans, pts))
for j in range(n_scans):
    matrix[j] = i_raw[edges[j]:edges[j+1]]
im = ax3.pcolormesh(wl, np.arange(1, n_scans+1), matrix,
                    cmap='jet', shading='auto')
ax3.set_xlabel("波长 (nm)", fontsize=12)
ax3.set_ylabel("扫描次数", fontsize=12)
ax3.set_title("光谱瀑布图（100次扫描）", fontsize=14, fontweight='bold')
cbar3 = plt.colorbar(im, ax=ax3)
cbar3.set_label("强度 (dBm)", fontsize=11)
fig3.tight_layout()
fig3.savefig(r"e:\claude\jour\26 06 06\spectrum_data30_waterfall.png", dpi=200)
print("已保存: spectrum_data30_waterfall.png")

print("\n全部生成完成！")

import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
from matplotlib.ticker import MultipleLocator

# 读取数据
csv_path = r"e:\claude\jour\26 06 06\26 06 06\spectrum_data36.0.csv"
wavelengths = []
intensities = []

with open(csv_path, 'r') as f:
    reader = csv.reader(f)
    header = next(reader)
    for row in reader:
        wavelengths.append(float(row[0]))
        intensities.append(float(row[1]))

wavelengths = np.array(wavelengths)
intensities = np.array(intensities)

N = len(wavelengths)
print(f"总数据点数: {N}")

# 检测扫描周期：找波长跳回起点的位置
scan_edges = [0]
for i in range(1, N):
    if wavelengths[i] < wavelengths[i-1]:
        scan_edges.append(i)
scan_edges.append(N)

n_scans = len(scan_edges) - 1
print(f"扫描次数: {n_scans}")
points_per_scan = scan_edges[1] - scan_edges[0]
print(f"每次扫描点数: {points_per_scan}")

# 验证所有周期点数一致
for i in range(n_scans):
    n_pts = scan_edges[i+1] - scan_edges[i]
    if n_pts != points_per_scan:
        print(f"  警告: 扫描 {i+1} 有 {n_pts} 个点 (预期 {points_per_scan})")

# 提取第一轮扫描
wl_1 = wavelengths[:points_per_scan]
inten_1 = intensities[:points_per_scan]

# 计算平均光谱
intensity_matrix = np.zeros((n_scans, points_per_scan))
for i in range(n_scans):
    start = scan_edges[i]
    end = scan_edges[i+1]
    intensity_matrix[i] = intensities[start:end]

average_intensity = intensity_matrix.mean(axis=0)
std_intensity = intensity_matrix.std(axis=0)

print(f"波长范围: {wl_1[0]:.2f} ~ {wl_1[-1]:.2f} nm")
print(f"强度范围: 单次 [{inten_1.min():.2f}, {inten_1.max():.2f}] dBm")
print(f"强度范围: 平均 [{average_intensity.min():.2f}, {average_intensity.max():.2f}] dBm")

# ========== 图1: 单次扫描光谱 ==========
fig1, ax1 = plt.subplots(1, 1, figsize=(14, 5))
ax1.plot(wl_1, inten_1, linewidth=0.5, color='#1f77b4')
ax1.set_xlabel("波长 (nm)", fontsize=12)
ax1.set_ylabel("强度 (dBm)", fontsize=12)
ax1.set_title("单次扫描光谱", fontsize=14)
ax1.grid(True, alpha=0.3)
ax1.xaxis.set_major_locator(MultipleLocator(2))
ax1.xaxis.set_minor_locator(MultipleLocator(0.5))
ax1.yaxis.set_minor_locator(MultipleLocator(0.5))
fig1.tight_layout()
fig1.savefig(r"e:\claude\jour\26 06 06\spectrum_single.png", dpi=200)
print("\n图1 已保存: spectrum_single.png")

# ========== 图2: 100次扫描热力图 ==========
fig2, ax2 = plt.subplots(1, 1, figsize=(14, 6))
im = ax2.pcolormesh(wl_1, np.arange(1, n_scans+1), intensity_matrix,
                     cmap='jet', shading='auto')
ax2.set_xlabel("波长 (nm)", fontsize=12)
ax2.set_ylabel("扫描次数", fontsize=12)
ax2.set_title(f"光谱瀑布图（{n_scans} 次扫描）", fontsize=14)
cbar2 = plt.colorbar(im, ax=ax2)
cbar2.set_label("强度 (dBm)", fontsize=11)
fig2.tight_layout()
fig2.savefig(r"e:\claude\jour\26 06 06\spectrum_waterfall.png", dpi=200)
print("图2 已保存: spectrum_waterfall.png")

# ========== 图3: 平均光谱 + 标准差带 ==========
fig3, ax3 = plt.subplots(1, 1, figsize=(14, 5))
ax3.fill_between(wl_1, average_intensity - std_intensity, average_intensity + std_intensity,
                 alpha=0.3, color='steelblue', label='±1σ 标准差')
ax3.plot(wl_1, average_intensity, linewidth=1.0, color='#d62728', label='平均光谱')
ax3.set_xlabel("波长 (nm)", fontsize=12)
ax3.set_ylabel("强度 (dBm)", fontsize=12)
ax3.set_title(f"平均光谱（{n_scans} 次扫描，σ ≈ {std_intensity.mean():.3f} dBm）", fontsize=14)
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3)
ax3.xaxis.set_major_locator(MultipleLocator(2))
ax3.xaxis.set_minor_locator(MultipleLocator(0.5))
fig3.tight_layout()
fig3.savefig(r"e:\claude\jour\26 06 06\spectrum_averaged.png", dpi=200)
print("图3 已保存: spectrum_averaged.png")

# ========== 图4: 多曲线叠加对比 ==========
fig4, ax4 = plt.subplots(1, 1, figsize=(14, 5))
show_scans = [0, 9, 19, 29, 49, 99]  # 展示其中6轮
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(show_scans)))
for idx, (si, c) in enumerate(zip(show_scans, colors)):
    ax4.plot(wl_1, intensity_matrix[si], linewidth=0.5, color=c, alpha=0.8,
             label=f'第 {si+1} 次')
ax4.plot(wl_1, average_intensity, linewidth=1.5, color='black', label='平均值', zorder=10)
ax4.set_xlabel("波长 (nm)", fontsize=12)
ax4.set_ylabel("强度 (dBm)", fontsize=12)
ax4.set_title("多次扫描叠加对比", fontsize=14)
ax4.legend(fontsize=8, ncol=4)
ax4.grid(True, alpha=0.3)
fig4.tight_layout()
fig4.savefig(r"e:\claude\jour\26 06 06\spectrum_overlay.png", dpi=200)
print("图4 已保存: spectrum_overlay.png")

print("\n=== 完成 ===")

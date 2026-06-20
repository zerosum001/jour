"""
逆向生成光谱
============
测量光谱 P_measured(λ) = P_source(λ) × T_FBG(λ)
逆向分解：
  1. 估计光源包络 P_source(λ)  →  多项式拟合光谱上边缘
  2. T_FBG(λ) = P_measured / P_source  →  FBG 透射谱
  3. R_FBG(λ) = 1 - T_FBG(λ)  →  FBG 反射谱（逆向生成）
"""

import csv
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
from matplotlib.ticker import MultipleLocator

# ========== 1. 读取并平均 ==========
csv_path = r"e:\claude\jour\26 06 06\spectrum_data30.0.csv"
wl_raw, inten_raw = [], []
with open(csv_path, 'r') as f:
    next(f)
    for row in csv.reader(f):
        wl_raw.append(float(row[0]))
        inten_raw.append(float(row[1]))
wl_raw = np.array(wl_raw)
inten_raw = np.array(inten_raw)

# 找扫描边界
edges = [0]
for i in range(1, len(wl_raw)):
    if wl_raw[i] < wl_raw[i-1]:
        edges.append(i)
edges.append(len(wl_raw))
n_scans = len(edges) - 1
pts = edges[1] - edges[0]

# 100次平均
matrix = np.zeros((n_scans, pts))
for i in range(n_scans):
    matrix[i] = inten_raw[edges[i]:edges[i+1]]
avg_dBm = matrix.mean(axis=0)
wl = wl_raw[:pts]

print(f"扫描次数: {n_scans}, 每次点数: {pts}")
print(f"波长: {wl[0]:.2f} ~ {wl[-1]:.2f} nm,  步进: {(wl[1]-wl[0])*1000:.0f} pm")
print(f"强度: {avg_dBm.min():.2f} ~ {avg_dBm.max():.2f} dBm")
print(f"扫描间噪声 σ ≈ {matrix.std(axis=0).mean():.3f} dBm")

# ========== 2. dBm → mW 线性转换 ==========
avg_mW = 10 ** (avg_dBm / 10)  # 线性功率 (mW)，比例量

# ========== 3. 估计光源包络 ==========
# 核心思路：FBG 透射凹陷是 ~0.5 nm 宽度的窄带特征
#           光源谱是 ~20 nm 宽度的宽带特征
#           → 用宽窗口滚动的 p90 分位数逼近光源包络，排除 FBG 凹陷

# 方法1：滚动 p95 分位数（取上边缘，忽略窄带凹陷）
window_nm = 4.0  # 4 nm 窗口 >> FBG 宽度 ~0.5 nm
half_win = int(window_nm / 2 / ((wl[1] - wl[0])))

envelope_roll = np.zeros_like(avg_dBm)
for i in range(pts):
    lo = max(0, i - half_win)
    hi = min(pts, i + half_win)
    # 取窗口内上 5% 分位数（即 p95），排除 FBG 窄带凹陷
    # 在 dBm 域直接取最大值包络更合理
    envelope_roll[i] = np.percentile(avg_dBm[lo:hi], 90)

# 然后对滚动包络做平滑，去掉分段痕迹
from scipy.ndimage import uniform_filter1d
smooth_win = int(2.0 / ((wl[1] - wl[0])))  # 2 nm 平滑窗口
source_envelope_dBm = uniform_filter1d(envelope_roll, smooth_win)

# ========== 4. 逆向分解 ==========
# 测量谱 (dBm) = 光源包络 (dBm) + T_FBG (dB)
# 在 mW 域: P_meas = P_source × T_FBG
source_mW = 10 ** (source_envelope_dBm / 10)

# T_FBG = P_meas / P_source
T_fbg = avg_mW / source_mW

# 归一化透射谱 (dB)
T_fbg_dB = 10 * np.log10(T_fbg)

# 反射谱 R = 1 - T
R_fbg = 1 - T_fbg

# 反射谱 (dB)
R_fbg_dB = 10 * np.log10(R_fbg)
# 对接近 0 的值裁剪
R_fbg_dB = np.clip(R_fbg_dB, -80, 0)

# ========== 5. 输出结果 ==========
print(f"\n{'='*60}")
print("逆向分解结果")
print(f"{'='*60}")

# 找 FBG 中心波长（透射谱最低点 = 反射谱最高点）
dip_idx = np.argmin(T_fbg)
bragg_wl = wl[dip_idx]
print(f"Bragg 波长: {bragg_wl:.4f} nm")
print(f"透射率最小值: {T_fbg.min()*100:.2f}%")
print(f"反射率最大值: {R_fbg.max()*100:.2f}%")

# 透射损耗
T_dip_dB = 10 * np.log10(T_fbg[dip_idx])
print(f"透射深度: {T_dip_dB:.1f} dB")

# FWHM (在半高反射处)
half_R = R_fbg.max() / 2
above_half = np.where(R_fbg > half_R)[0]
if len(above_half) > 0:
    wl_left = wl[above_half[0]]
    wl_right = wl[above_half[-1]]
    fwhm = wl_right - wl_left
    print(f"反射谱 FWHM: {fwhm*1000:.1f} pm  ({fwhm:.4f} nm)")
    print(f"反射谱 3dB 带宽: {299792458/(wl_left*1e-9) - 299792458/(wl_right*1e-9):.1f} GHz")

# ========== 6. 绘图 ==========

# --- 图1: 光源包络估计 ---
fig1, ax1 = plt.subplots(1, 1, figsize=(15, 5))
ax1.plot(wl, avg_dBm, linewidth=0.6, color='gray', alpha=0.6, label='100次平均测量谱')
ax1.plot(wl, source_envelope_dBm, linewidth=2, color='#d62728', label='估算的光源包络（滚动p90+平滑）')
ax1.set_xlabel("波长 (nm)", fontsize=12)
ax1.set_ylabel("强度 (dBm)", fontsize=12)
ax1.set_title("第1步：估算光源宽谱包络", fontsize=14)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.xaxis.set_major_locator(MultipleLocator(2))
ax1.xaxis.set_minor_locator(MultipleLocator(1))
fig1.tight_layout()
fig1.savefig(r"e:\claude\jour\26 06 06\reverse_step1_envelope.png", dpi=200)
print("已保存: reverse_step1_envelope.png")

# --- 图2: FBG 透射谱和反射谱 ---
fig2, axes2 = plt.subplots(2, 1, figsize=(15, 8))

# 上子图: 透射/反射率 (线性)
ax2a = axes2[0]
ax2a.plot(wl, T_fbg * 100, linewidth=1, color='#1f77b4', label='透射率 T(λ)')
ax2a.plot(wl, R_fbg * 100, linewidth=1.5, color='#d62728', label='反射率 R(λ)')
ax2a.axvline(bragg_wl, color='black', linestyle='--', alpha=0.4, linewidth=0.8)
ax2a.axhline(50, color='gray', linestyle=':', alpha=0.4)
ax2a.annotate(f'Bragg: {bragg_wl:.4f} nm',
              xy=(bragg_wl, 50), fontsize=10,
              ha='right', color='black')
ax2a.set_ylabel("比率 (%)", fontsize=12)
ax2a.set_title("第2步：FBG 透射谱 & 反射谱（线性坐标）", fontsize=13)
ax2a.legend(fontsize=10, loc='center right')
ax2a.grid(True, alpha=0.3)
ax2a.set_ylim(-5, 105)

# 下子图: 透射/反射 (dB)
ax2b = axes2[1]
ax2b.plot(wl, T_fbg_dB, linewidth=1, color='#1f77b4', label='透射损耗 T(λ) dB')
ax2b.plot(wl, R_fbg_dB, linewidth=1.5, color='#d62728', label='反射 R(λ) dB')
ax2b.axvline(bragg_wl, color='black', linestyle='--', alpha=0.4, linewidth=0.8)
ax2b.axhline(-3, color='gray', linestyle=':', alpha=0.4)
ax2b.annotate(f'FWHM ≈ {fwhm*1000:.0f} pm',
              xy=(bragg_wl, -3), fontsize=10, ha='left', color='#d62728')
ax2b.set_xlabel("波长 (nm)", fontsize=12)
ax2b.set_ylabel("比率 (dB)", fontsize=12)
ax2b.set_title("第2步：FBG 透射谱 & 反射谱（对数坐标 dB）", fontsize=13)
ax2b.legend(fontsize=10, loc='lower right')
ax2b.grid(True, alpha=0.3)
ax2b.set_ylim(T_fbg_dB.min() * 1.2, 2)

for ax in axes2:
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_minor_locator(MultipleLocator(1))

fig2.tight_layout()
fig2.savefig(r"e:\claude\jour\26 06 06\reverse_step2_fbg_spectrum.png", dpi=200)
print("已保存: reverse_step2_fbg_spectrum.png")

# --- 图3: 综合对比 ---
fig3, axes3 = plt.subplots(3, 1, figsize=(15, 10), gridspec_kw={'height_ratios': [2, 1.5, 1.5]})

# 上: 原始测量 + 光源包络
ax3a = axes3[0]
ax3a.plot(wl, avg_dBm, linewidth=0.6, color='gray', alpha=0.7, label='测量谱 (100次平均)')
ax3a.plot(wl, source_envelope_dBm, linewidth=2, color='#1f77b4', label='光源包络')
ax3a.set_ylabel("强度 (dBm)", fontsize=11)
ax3a.set_title("逆向光谱分解总览", fontsize=14)
ax3a.legend(fontsize=9, loc='lower right')
ax3a.grid(True, alpha=0.3)

# 中: 透射谱
ax3b = axes3[1]
ax3b.plot(wl, T_fbg * 100, linewidth=1.2, color='#1f77b4')
ax3b.axhline(100, color='gray', linestyle=':', alpha=0.3)
ax3b.set_ylabel("透射率 (%)", fontsize=11, color='#1f77b4')
ax3b.tick_params(axis='y', labelcolor='#1f77b4')
ax3b.grid(True, alpha=0.3)

# 下: 反射谱
ax3c = axes3[2]
ax3c.fill_between(wl, 0, R_fbg * 100, alpha=0.4, color='#d62728')
ax3c.plot(wl, R_fbg * 100, linewidth=1.2, color='#d62728')
ax3c.set_xlabel("波长 (nm)", fontsize=12)
ax3c.set_ylabel("反射率 (%)", fontsize=11, color='#d62728')
ax3c.tick_params(axis='y', labelcolor='#d62728')
ax3c.grid(True, alpha=0.3)

for ax in axes3:
    ax.xaxis.set_major_locator(MultipleLocator(2))
    ax.xaxis.set_minor_locator(MultipleLocator(1))

# 标注 Bragg 波长
for ax in axes3:
    ax.axvline(bragg_wl, color='black', linestyle='--', alpha=0.5, linewidth=0.8)

fig3.tight_layout()
fig3.savefig(r"e:\claude\jour\26 06 06\reverse_overview.png", dpi=200)
print("已保存: reverse_overview.png")

print(f"\n{'='*60}")
print("逆向生成完成")
print(f"{'='*60}")
print(f"""
  物理模型:  P_measured(λ) = P_source(λ) × T_FBG(λ)

  结果:
    Bragg 波长:  {bragg_wl:.4f} nm
    反射率峰值:  {R_fbg.max()*100:.1f}%
    透射深度:    {T_dip_dB:.1f} dB
    FWHM:        {fwhm*1000:.0f} pm
    3dB 带宽:    {299792458/(wl_left*1e-9) - 299792458/(wl_right*1e-9):.1f} GHz
""")

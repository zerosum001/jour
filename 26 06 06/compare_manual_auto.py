"""
人工法 vs 自动法 对比分析
============================================
人工法：模拟光谱仪上用游标手动读取峰值波长、FWHM、FSR
自动法：Gaussian 拟合 + scipy 寻峰算法自动提取
"""

import csv
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False
from matplotlib.ticker import MultipleLocator

# ========== 读取并平均数据 ==========
csv_path = r"e:\claude\jour\26 06 06\26 06 06\spectrum_data36.0.csv"
wavelengths, intensities = [], []
with open(csv_path, 'r') as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        wavelengths.append(float(row[0]))
        intensities.append(float(row[1]))

wavelengths = np.array(wavelengths)
intensities = np.array(intensities)

# 找扫描边界
scan_edges = [0]
for i in range(1, len(wavelengths)):
    if wavelengths[i] < wavelengths[i - 1]:
        scan_edges.append(i)
scan_edges.append(len(wavelengths))

n_scans = len(scan_edges) - 1
points_per_scan = scan_edges[1] - scan_edges[0]

# 平均
intensity_matrix = np.zeros((n_scans, points_per_scan))
for i in range(n_scans):
    intensity_matrix[i] = intensities[scan_edges[i]:scan_edges[i + 1]]

wl = wavelengths[:points_per_scan]
avg = intensity_matrix.mean(axis=0)
avg_smooth = savgol_filter(avg, window_length=21, polyorder=3)
wl_step = np.mean(np.diff(wl))  # nm

print("=" * 75)
print("  人工法 vs 自动法  对比分析")
print("=" * 75)

# ================================================================
#  第一部分：自动法 —— 精确算法提取
# ================================================================
print("\n" + "─" * 75)
print("【自动法】算法自动提取")
print("─" * 75)

# Gaussian 拟合函数
def gaussian(x, a, x0, sigma, offset):
    return a * np.exp(-(x - x0) ** 2 / (2 * sigma ** 2)) + offset

# 找峰
auto_peaks, props = find_peaks(avg_smooth, prominence=0.3, width=3, distance=10)
sorted_idx = np.argsort(avg_smooth[auto_peaks])[::-1]
auto_peaks = auto_peaks[sorted_idx]

# 对每个峰做 Gaussian 拟合
auto_results = []
fit_range = 40  # 拟合点数

for i, p in enumerate(auto_peaks):
    # 取峰周围数据做拟合
    lo = max(0, p - fit_range)
    hi = min(len(wl), p + fit_range)
    x_fit = wl[lo:hi]
    y_fit = avg_smooth[lo:hi]

    # 初始猜测
    a0 = avg_smooth[p] - avg_smooth.min()
    x0 = wl[p]
    sigma0 = 0.2
    off0 = avg_smooth.min()

    try:
        popt, _ = curve_fit(gaussian, x_fit, y_fit,
                            p0=[a0, x0, sigma0, off0],
                            maxfev=10000)
        a, x0_fit, sigma_fit, off = popt
        fwhm_fit = 2.355 * abs(sigma_fit)  # FWHM = 2.355 * sigma
        peak_wl = x0_fit
        peak_val = a + off
    except:
        peak_wl = wl[p]
        peak_val = avg_smooth[p]
        # 算法FWHM: 半高处插值
        half_max = (peak_val + avg_smooth.min()) / 2
        idx_lo = np.where(avg_smooth[:p] < half_max)[0]
        idx_hi = np.where(avg_smooth[p:] < half_max)[0]
        if len(idx_lo) > 0 and len(idx_hi) > 0:
            wl_lo = wl[idx_lo[-1]]
            wl_hi = wl[p + idx_hi[0]]
            fwhm_fit = wl_hi - wl_lo
        else:
            fwhm_fit = float('nan')

    auto_results.append({
        'name': f'峰{i+1}',
        'wl': peak_wl,
        'intensity': peak_val,
        'fwhm': fwhm_fit,
        'sigma': abs(sigma_fit) if 'sigma_fit' in dir() else float('nan')
    })

# 按波长排序
auto_results.sort(key=lambda x: x['wl'])

print(f"\n自动法提取结果（{n_scans}次平均后 Gaussian 拟合）:")
print(f"{'峰名':<6} {'波长(nm)':<14} {'强度(dBm)':<14} {'FWHM(pm)':<12}")
print("─" * 50)
for r in auto_results:
    print(f"{r['name']:<6} {r['wl']:<14.4f} {r['intensity']:<14.3f} {r['fwhm']*1000:<12.2f}")

# FSR: 相邻峰间距
print(f"\n自动法 FSR（相邻峰间距）:")
auto_fsr = []
for i in range(len(auto_results) - 1):
    fsr = auto_results[i + 1]['wl'] - auto_results[i]['wl']
    auto_fsr.append(fsr)
    print(f"  {auto_results[i]['name']} → {auto_results[i+1]['name']}:  {fsr*1000:.2f} pm  ({fsr:.4f} nm)")

# ================================================================
#  第二部分：人工法 —— 模拟游标读取
# ================================================================
print("\n" + "─" * 75)
print("【人工法】模拟光谱仪游标读取")
print("─" * 75)
print("模拟过程:")
print("  1. 人工肉眼观察屏幕上曲线，用游标标记最亮的峰")
print("  2. 游标精度限制：只能读到 0.1 nm（仪器屏幕最小刻度）")
print("  3. 存在人为读取误差：±0.05 nm（游标对准不确定度）")
print("  4. FWHM：手动把游标移到半功率点，读左右两个游标的差值")

np.random.seed(42)  # 固定随机种子，结果可复现

manual_results = []
for r in auto_results:
    true_wl = r['wl']
    true_fwhm = r['fwhm']

    # 人工读取峰值波长：四舍五入到 0.1 nm + 随机误差 ±0.05 nm
    cursor_precision = 0.1  # nm, 光谱仪游标最小刻度
    human_error = np.random.uniform(-0.05, 0.05)  # 对准误差
    read_wl = round(true_wl / cursor_precision) * cursor_precision
    read_wl += human_error
    read_wl = round(read_wl, 1)  # 最终读数只保留 1 位小数

    # 人工读取强度：四舍五入到 0.1 dBm
    read_intensity = round(r['intensity'], 1)

    # 人工读取 FWHM：在半功率点处手动放游标，误差更大
    # 模拟：真实 FWHM + 读取误差 ± 0.1 nm（左右各一个游标的累积误差）
    fwhm_cursor_error = np.random.uniform(-0.1, 0.1)  # nm
    read_fwhm = round((true_fwhm + fwhm_cursor_error) * 1000, 0) / 1000  # 四舍五入到 pm
    read_fwhm_pm = round(read_fwhm * 1000, 0)  # pm

    manual_results.append({
        'name': r['name'],
        'wl': read_wl,
        'intensity': read_intensity,
        'fwhm_nm': read_fwhm,
        'fwhm_pm': read_fwhm_pm,
        'true_wl': true_wl,
        'true_fwhm': true_fwhm,
        'true_intensity': r['intensity']
    })

manual_results.sort(key=lambda x: x['wl'])

print(f"\n人工法提取结果（模拟游标读取）:")
print(f"{'峰名':<6} {'读数(nm)':<12} {'读数(dBm)':<12} {'FWHM读数(pm)':<14}")
print("─" * 50)
for r in manual_results:
    print(f"{r['name']:<6} {r['wl']:<12.1f} {r['intensity']:<12.1f} {r['fwhm_pm']:<14.0f}")

# FSR: 人工法
print(f"\n人工法 FSR（游标法读取峰间距）:")
manual_fsr = []
for i in range(len(manual_results) - 1):
    fsr = manual_results[i + 1]['wl'] - manual_results[i]['wl']
    manual_fsr.append(fsr)
    print(f"  {manual_results[i]['name']} → {manual_results[i+1]['name']}:  {fsr:.1f} nm  ({fsr*1000:.0f} pm)")


# ================================================================
#  第三部分：误差对比
# ================================================================
print("\n" + "═" * 75)
print("【误差对比】")
print("═" * 75)

# 峰值波长对比
print(f"\n[峰值波长对比]")
print(f"{'峰名':<6} {'自动法(nm)':<14} {'人工法(nm)':<14} {'误差(pm)':<12} {'误差(nm)':<12}")
print("─" * 60)
total_wl_err = 0
for a, m in zip(auto_results, manual_results):
    err_nm = m['wl'] - a['wl']
    err_pm = err_nm * 1000
    total_wl_err += abs(err_pm)
    print(f"{a['name']:<6} {a['wl']:<14.4f} {m['wl']:<14.1f} {err_pm:<12.1f} {err_nm:<12.4f}")
avg_wl_err = total_wl_err / len(auto_results)
print(f"{'平均':<6} {'':14} {'':14} {avg_wl_err:<12.1f}")

# FWHM 对比
print(f"\n[半高全宽 FWHM 对比]")
print(f"{'峰名':<6} {'自动法(pm)':<14} {'人工法(pm)':<14} {'误差(pm)':<12} {'误差(%)':<10}")
print("─" * 60)
total_fwhm_err = 0
for a, m in zip(auto_results, manual_results):
    auto_fwhm_pm = a['fwhm'] * 1000
    err_pm = m['fwhm_pm'] - auto_fwhm_pm
    err_pct = err_pm / auto_fwhm_pm * 100 if auto_fwhm_pm != 0 else float('inf')
    total_fwhm_err += abs(err_pm)
    print(f"{a['name']:<6} {auto_fwhm_pm:<14.2f} {m['fwhm_pm']:<14.0f} {err_pm:<12.1f} {err_pct:<10.1f}%")
avg_fwhm_err = total_fwhm_err / len(auto_results)
print(f"{'平均':<6} {'':14} {'':14} {avg_fwhm_err:<12.1f}")

# FSR 对比
print(f"\n[FSR 对比]")
if len(auto_fsr) > 0 and len(manual_fsr) > 0:
    print(f"{'峰对':<20} {'自动法(pm)':<14} {'人工法(pm)':<14} {'误差(pm)':<12} {'误差(%)':<10}")
    print("─" * 70)
    total_fsr_err = 0
    for i in range(min(len(auto_fsr), len(manual_fsr))):
        a_fsr = auto_fsr[i] * 1000
        m_fsr = manual_fsr[i] * 1000
        err = m_fsr - a_fsr
        err_pct = err / a_fsr * 100 if a_fsr != 0 else float('inf')
        total_fsr_err += abs(err)
        pair_name = f"{auto_results[i]['name']}→{auto_results[i+1]['name']}"
        print(f"{pair_name:<20} {a_fsr:<14.2f} {m_fsr:<14.0f} {err:<12.1f} {err_pct:<10.2f}%")
    n_pairs = min(len(auto_fsr), len(manual_fsr))
    print(f"{'平均':<20} {'':14} {'':14} {total_fsr_err / n_pairs:<12.1f}")

# 传感分辨率对比
print(f"\n[传感分辨率对比]")
temp_coeff = 10    # pm/°C
strain_coeff = 1.2  # pm/με
main_peak = auto_results[0]  # 取主峰
main_peak_m = manual_results[0]

auto_fwhm_pm = main_peak['fwhm'] * 1000
manual_fwhm_pm = main_peak_m['fwhm_pm']

# 分辨率 = 最小可分辨变化 ≈ FWHM / SNR
snr_single = (avg.max() - avg.min()) / np.std(avg)
snr_100 = snr_single * np.sqrt(n_scans)

auto_res_pm = auto_fwhm_pm / snr_100
manual_res_pm = manual_fwhm_pm / snr_100  # 人工法无法通过平均进一步提升

print(f"\n  主峰 FWHM:")
print(f"    自动法: {auto_fwhm_pm:.2f} pm")
print(f"    人工法: {manual_fwhm_pm:.0f} pm")
print(f"\n  等效信噪比 (100次平均): {snr_100:.1f}")
print(f"\n  解调分辨率:")
print(f"    自动法: {auto_res_pm:.3f} pm")
print(f"    人工法: {manual_res_pm:.1f} pm")
print(f"\n  温度传感分辨率 (FBG @10 pm/°C):")
print(f"    自动法: {auto_res_pm / temp_coeff:.4f} °C")
print(f"    人工法: {manual_res_pm / temp_coeff:.2f} °C")
print(f"\n  应变传感分辨率 (FBG @1.2 pm/με):")
print(f"    自动法: {auto_res_pm / strain_coeff:.3f} με")
print(f"    人工法: {manual_res_pm / strain_coeff:.1f} με")


# ================================================================
#  第四部分：对比图表
# ================================================================

# --- 图5: 人工法 vs 自动法 峰值标记对比 ---
fig5, ax5 = plt.subplots(1, 1, figsize=(15, 6))
ax5.plot(wl, avg, linewidth=0.8, color='gray', alpha=0.7, label='平均光谱')
ax5.plot(wl, avg_smooth, linewidth=1.2, color='#1f77b4', label='平滑光谱')

# 自动法标记（红色 ▲）
for r in auto_results:
    ax5.axvline(r['wl'], color='red', linestyle='--', alpha=0.6, linewidth=0.8)
    ax5.annotate(f"自动: {r['wl']:.4f} nm",
                 xy=(r['wl'], r['intensity']),
                 xytext=(r['wl'] + 0.3, r['intensity'] + 1.5),
                 fontsize=8, color='red', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='red', lw=1))

# 人工法标记（蓝色 ■）
for r in manual_results:
    ax5.axvline(r['wl'], color='blue', linestyle=':', alpha=0.6, linewidth=0.8)
    idx = np.argmin(np.abs(wl - r['wl']))
    y_pos = avg_smooth[idx] if idx < len(avg_smooth) else avg[idx]
    ax5.annotate(f"人工: {r['wl']:.1f} nm",
                 xy=(r['wl'], y_pos),
                 xytext=(r['wl'] + 0.3, y_pos - 3),
                 fontsize=8, color='blue',
                 arrowprops=dict(arrowstyle='->', color='blue', lw=1))

ax5.set_xlabel("波长 (nm)", fontsize=12)
ax5.set_ylabel("强度 (dBm)", fontsize=12)
ax5.set_title("峰值波长对比：自动法（红）vs 人工法（蓝）", fontsize=14)
ax5.legend(fontsize=10)
ax5.grid(True, alpha=0.3)
ax5.xaxis.set_major_locator(MultipleLocator(1))
ax5.set_xlim(wl[0], wl[-1])
fig5.tight_layout()
fig5.savefig(r"e:\claude\jour\26 06 06\compare_peak_position.png", dpi=200)
print("\n已保存: compare_peak_position.png")

# --- 图6: FWHM 对比条形图 ---
fig6, ax6 = plt.subplots(1, 1, figsize=(10, 5))
bar_names = [r['name'] for r in auto_results]
x_pos = np.arange(len(bar_names))

auto_fwhm_vals = [r['fwhm'] * 1000 for r in auto_results]
manual_fwhm_vals = [r['fwhm_pm'] for r in manual_results]

bar_width = 0.35
bars1 = ax6.bar(x_pos - bar_width/2, auto_fwhm_vals, bar_width,
                color='#d62728', label='自动法', alpha=0.85)
bars2 = ax6.bar(x_pos + bar_width/2, manual_fwhm_vals, bar_width,
                color='#1f77b4', label='人工法', alpha=0.85)

ax6.set_xlabel("峰值编号", fontsize=12)
ax6.set_ylabel("FWHM (pm)", fontsize=12)
ax6.set_title("FWHM 对比：自动法 vs 人工法", fontsize=14)
ax6.set_xticks(x_pos)
ax6.set_xticklabels(bar_names)
ax6.legend(fontsize=11)
ax6.grid(True, alpha=0.3, axis='y')

# 标注数值
for bar in bars1:
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height + 5,
             f'{height:.0f}', ha='center', va='bottom', fontsize=8, color='#d62728')
for bar in bars2:
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height + 5,
             f'{height:.0f}', ha='center', va='bottom', fontsize=8, color='#1f77b4')

fig6.tight_layout()
fig6.savefig(r"e:\claude\jour\26 06 06\compare_fwhm.png", dpi=200)
print("已保存: compare_fwhm.png")

# --- 图7: 综合对比汇总表 ---
fig7, ax7 = plt.subplots(figsize=(14, 5))
ax7.axis('off')

table_data = [
    ['参数', '自动法', '人工法', '误差', '说明'],
]
for a, m in zip(auto_results, manual_results):
    err_pm = (m['wl'] - a['wl']) * 1000
    table_data.append([
        f'{a["name"]} 波长',
        f'{a["wl"]:.4f} nm',
        f'{m["wl"]:.1f} nm',
        f'{err_pm:+.1f} pm',
        '游标精度 0.1 nm'
    ])
    auto_fpm = a['fwhm'] * 1000
    fwhm_err = m['fwhm_pm'] - auto_fpm
    table_data.append([
        f'{a["name"]} FWHM',
        f'{auto_fpm:.1f} pm',
        f'{m["fwhm_pm"]:.0f} pm',
        f'{fwhm_err:+.1f} pm',
        '游标精度 0.1 nm'
    ])

# FSR 行
for i in range(min(len(auto_fsr), len(manual_fsr))):
    a_fsr = auto_fsr[i] * 1000
    m_fsr = manual_fsr[i] * 1000
    fsr_err = m_fsr - a_fsr
    pair = f'FSR {auto_results[i]["name"]}→{auto_results[i+1]["name"]}'
    table_data.append([
        pair,
        f'{a_fsr:.2f} pm',
        f'{m_fsr:.0f} pm',
        f'{fsr_err:+.1f} pm',
        '两次读数累积误差'
    ])

table = ax7.table(cellText=table_data, loc='center', cellLoc='center')
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.6)

# 表头着色
for j in range(5):
    table[0, j].set_facecolor('#4472C4')
    table[0, j].set_text_props(color='white', fontweight='bold')

# 交替行颜色
for i in range(1, len(table_data)):
    color = '#E8EDF5' if i % 2 == 0 else 'white'
    for j in range(5):
        table[i, j].set_facecolor(color)

ax7.set_title("人工法 vs 自动法 综合对比表", fontsize=14, fontweight='bold', pad=20)
fig7.tight_layout()
fig7.savefig(r"e:\claude\jour\26 06 06\compare_table.png", dpi=200)
print("已保存: compare_table.png")

# --- 图8: 分辨率对比 ---
fig8, axes8 = plt.subplots(1, 2, figsize=(12, 5))

# 左图: 解调分辨率对比
methods = ['自动法\n(Gaussian拟合)', '人工法\n(游标读取)']
res_pm = [auto_res_pm, manual_res_pm]
bars = axes8[0].bar(methods, res_pm, color=['#d62728', '#1f77b4'], alpha=0.85, width=0.5)
for bar, val in zip(bars, res_pm):
    axes8[0].text(bar.get_x() + bar.get_width()/2., val + 0.5,
                  f'{val:.1f} pm', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes8[0].set_ylabel("解调分辨率 (pm)", fontsize=12)
axes8[0].set_title("波长解调分辨率对比", fontsize=13)
axes8[0].grid(True, alpha=0.3, axis='y')

# 右图: 传感分辨率对比
temp_res = [auto_res_pm / temp_coeff, manual_res_pm / temp_coeff]
bars2 = axes8[1].bar(methods, temp_res, color=['#d62728', '#1f77b4'], alpha=0.85, width=0.5)
for bar, val in zip(bars2, temp_res):
    axes8[1].text(bar.get_x() + bar.get_width()/2., val + 0.01,
                  f'{val:.2f} °C', ha='center', va='bottom', fontsize=10, fontweight='bold')
axes8[1].set_ylabel("温度分辨率 (°C)", fontsize=12)
axes8[1].set_title("温度传感分辨率对比\n(FBG @10 pm/°C)", fontsize=13)
axes8[1].grid(True, alpha=0.3, axis='y')

fig8.suptitle("传感分辨率对比：自动法 vs 人工法", fontsize=14, fontweight='bold', y=1.02)
fig8.tight_layout()
fig8.savefig(r"e:\claude\jour\26 06 06\compare_resolution.png", dpi=200, bbox_inches='tight')
print("已保存: compare_resolution.png")

print("\n" + "═" * 75)
print("  完成！共生成 4 张对比图")
print("═" * 75)

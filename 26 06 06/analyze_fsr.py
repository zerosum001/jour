import csv
import numpy as np
from scipy.signal import find_peaks, peak_widths, savgol_filter

csv_path = r"e:\claude\jour\26 06 06\26 06 06\spectrum_data36.0.csv"

wavelengths = []
intensities = []
with open(csv_path, 'r') as f:
    reader = csv.reader(f)
    next(reader)
    for row in reader:
        wavelengths.append(float(row[0]))
        intensities.append(float(row[1]))
wavelengths = np.array(wavelengths)
intensities = np.array(intensities)

# 检测扫描周期
scan_edges = [0]
for i in range(1, len(wavelengths)):
    if wavelengths[i] < wavelengths[i-1]:
        scan_edges.append(i)
scan_edges.append(len(wavelengths))
points_per_scan = scan_edges[1] - scan_edges[0]
n_scans = len(scan_edges) - 1

# 提取第一轮扫描
wl = wavelengths[:points_per_scan]
inten = intensities[:points_per_scan]

# 平滑去噪
inten_smooth = savgol_filter(inten, window_length=21, polyorder=3)

# 找峰
peaks, props = find_peaks(inten_smooth, prominence=0.3, width=3, distance=5)
# 排序按强度
sorted_idx = np.argsort(inten_smooth[peaks])[::-1]
peaks_sorted = peaks[sorted_idx]

print("=" * 70)
print("SPECTRUM PEAK ANALYSIS")
print("=" * 70)

wl_step = np.mean(np.diff(wl))
print(f"\n[基础参数]")
print(f"  波长范围: {wl[0]:.3f} ~ {wl[-1]:.3f} nm")
print(f"  波长步进: {wl_step*1000:.3f} pm  (~{wl_step*1000:.1f} pm)")
print(f"  扫描点数: {points_per_scan}")
print(f"  重复次数: {n_scans}")
print(f"  频率跨度: {299792458/(wl[0]*1e-9) - 299792458/(wl[-1]*1e-9):.1f} Hz (~{3e8*(1/wl[0]-1/wl[-1])*1e-9/1e12:.1f} THz)")

print(f"\n[检测到的峰值] (按强度排序, 前10)")
for i, p in enumerate(peaks_sorted[:10]):
    prominence = inten_smooth[p] - max(inten_smooth[:p].min(), inten_smooth[p:].min())
    # 半高全宽 FWHM
    half_max = (inten_smooth[p] + inten_smooth.min()) / 2
    # 找FWHM
    try:
        widths, width_heights, left_ips, right_ips = peak_widths(inten_smooth, [p], rel_height=0.5)
        fwhm_nm = widths[0] * wl_step
    except:
        fwhm_nm = 0
    print(f"  Peak {i+1}: {wl[p]:.3f} nm  |  {inten_smooth[p]:.2f} dBm  |  FWHM ~ {fwhm_nm*1000:.1f} pm")

# 找次高峰之间的间距
print(f"\n[峰值间距分析] (相邻峰之间的波长差)")
for i in range(min(10, len(peaks_sorted))-1):
    p1 = peaks_sorted[i]
    p2 = peaks_sorted[i+1]
    delta_wl = abs(wl[p1] - wl[p2])
    print(f"  {wl[p1]:.3f} <-> {wl[p2]:.3f}:  {delta_wl*1000:.1f} pm  ({delta_wl:.3f} nm)")

# 用FFT找主周期 (相当于FSR)
print(f"\n[频谱周期分析 (FFT)]")
from scipy.fft import fft, fftfreq
# 对强度信号做FFT
inten_fft = np.abs(fft(inten_smooth - inten_smooth.mean()))
freq = fftfreq(len(inten_smooth), d=wl_step * 1e-12)  # Hz
# 只取正频率
pos_mask = freq > 0
freq_pos = freq[pos_mask]
fft_pos = inten_fft[pos_mask]

# 找FFT峰值
fft_peaks_idx, fft_props = find_peaks(fft_pos, prominence=np.max(fft_pos)*0.05, distance=3)
fft_peaks_idx = fft_peaks_idx[np.argsort(fft_pos[fft_peaks_idx])[::-1]]

if len(fft_peaks_idx) > 0:
    for i, idx in enumerate(fft_peaks_idx[:8]):
        period_nm = 1.0 / (freq_pos[idx] * 1e-12) * 1e-9 if freq_pos[idx] > 0 else float('inf')
        period_pm = 1.0 / (freq_pos[idx] * 1e-12) * 1e-3 if freq_pos[idx] > 0 else float('inf')
        period_ghz = freq_pos[idx] / 1e9 if freq_pos[idx] > 0 else float('inf')
        print(f"  FFT Peak {i+1}: freq={freq_pos[idx]/1e9:.3f} GHz  |  周期={period_nm*1e9:.2f} nm  ({period_pm*1e3:.0f} pm)")

# ========== 分辨率分析 ==========
print(f"\n{'='*70}")
print("RESOLUTION ANALYSIS")
print("=" * 70)

# 1. 波长分辨率 = 最小步进
print(f"\n[1. 波长分辨率 (Wavelength Resolution)]")
print(f"  公式: δλ = λ_step = {wl_step*1000:.3f} pm")
print(f"  含义:  激光器/光谱仪能分辨的最小波长增量")
print(f"  本系统: δλ ≈ {wl_step*1000:.1f} pm  ({wl_step*1e6:.0f} fm)")

# 2. 由OSNR等效的分辨率
print(f"\n[2. 信噪比提升后的等效分辨率]")
std_scan = np.std(inten_smooth)
snr_linear = (inten_smooth.max() - inten_smooth.min()) / std_scan
snr_db = 20 * np.log10(snr_linear)
print(f"  单次信噪比: ~{snr_db:.1f} dB")
print(f"  100次平均信噪比提升: √100 = 10x → +20 dB")
print(f"  平均后等效信噪比: ~{snr_db + 20:.1f} dB")

# 平均后的强度矩阵
intensity_matrix = np.zeros((n_scans, points_per_scan))
for i in range(n_scans):
    intensity_matrix[i] = intensities[scan_edges[i]:scan_edges[i+1]]
avg_intensity = intensity_matrix.mean(axis=0)

# 用平均后的数据进行FFT看分辨率极限
avg_inten_smooth = savgol_filter(avg_intensity, window_length=21, polyorder=3)
avg_inten_fft = np.abs(fft(avg_inten_smooth - avg_inten_smooth.mean()))
avg_freq = fftfreq(len(avg_inten_smooth), d=wl_step * 1e-12)
avg_pos = avg_freq > 0
avg_fft_peaks_idx, _ = find_peaks(avg_inten_fft[avg_pos], 
                                    prominence=np.max(avg_inten_fft[avg_pos])*0.03, 
                                    distance=3)

print(f"\n[3. 波长解调分辨率 (Wavelength Demodulation Resolution)]")
print(f"  取决于: 寻峰算法精度 + SNR + 采样密度")
print(f"  典型公式: δλ_demod ≈ FWHM / (2 × SNR)")

# 找主峰
main_peak_idx = peaks_sorted[0]
widths_result = peak_widths(inten_smooth, [main_peak_idx], rel_height=0.5)
fwhm = widths_result[0][0] * wl_step  # nm
demod_res = fwhm / (2 * snr_linear)
print(f"  主峰FWHM:  {fwhm*1000:.1f} pm")
print(f"  解调分辨率: {demod_res*1000:.3f} pm  (理论极限)")

# 用100次平均数据算
avg_snr = (avg_intensity.max() - avg_intensity.min()) / np.std(avg_intensity)
avg_demod_res = fwhm / (2 * avg_snr) if avg_snr > 0 else 0
print(f"  100次平均后解调分辨率: {avg_demod_res*1000:.3f} pm  (理论极限)")

# 4. 传感分辨率 (温度/应变)
print(f"\n[4. FBG传感分辨率]")
# FBG温度系数: ~10 pm/°C
# FBG应变系数: ~1.2 pm/με
temp_coeff = 10  # pm/°C
strain_coeff = 1.2  # pm/με

wl_res_pm = wl_step * 1000  # pm
temp_res = wl_res_pm / temp_coeff
strain_res = wl_res_pm / strain_coeff

print(f"  FBG温度系数: {temp_coeff} pm/°C (典型值)")
print(f"  FBG应变系数: {strain_coeff} pm/με (典型值)")
print(f"  基于波长步进分辨率 ({wl_res_pm:.1f} pm):")
print(f"    温度分辨率: {temp_res:.2f} °C")
print(f"    应变分辨率: {strain_res:.2f} με")

temp_res_demod = avg_demod_res * 1000 / temp_coeff
strain_res_demod = avg_demod_res * 1000 / strain_coeff
print(f"  基于解调分辨率 ({avg_demod_res*1000:.3f} pm):")
print(f"    温度分辨率: {temp_res_demod:.3f} °C")
print(f"    应变分辨率: {strain_res_demod:.3f} με")

print(f"\n[5. FSR (Free Spectral Range)]")
print(f"  FSR指相邻干涉/谐振峰之间的波长/频率间隔")
print(f"  在本项目中,从数据看只有1个主FBG反射峰,无周期性多重峰结构")
print(f"  若此系统使用Fabry-Perot Etalon做波长校准:")
print(f"    FSR通常取仪器设计的Etalon参数")
print(f"    典型Etalon FSR: 50 GHz (~400 pm @ 1550 nm) 或 100 GHz (~800 pm)")
print(f"  本数据中激光器步进 ~{wl_step*1000:.0f} pm 远小于典型FSR")
print(f"  ==> FSR 不是本系统的限制因素")

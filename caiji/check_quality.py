import csv
import numpy as np
from scipy.signal import savgol_filter, find_peaks
from scipy.fft import fft

wl, i = [], []
with open(r'e:\claude\jour\caiji\spectrum_20260610_202348.csv') as f:
    next(f)
    for r in csv.reader(f):
        wl.append(float(r[0]))
        i.append(float(r[1]))
wl = np.array(wl)
i = np.array(i)

# 找多周期
edges = [0]
for j in range(1, len(wl)):
    if wl[j] < wl[j-1]:
        edges.append(j)
edges.append(len(wl))
n = len(edges) - 1
pts = edges[1] - edges[0]
d_wl = np.mean(np.diff(wl[:pts])) if pts > 1 else np.mean(np.diff(wl))

print(f'总数据点: {len(wl)}')
print(f'扫描次数: {n}')
print(f'每扫描点数: {pts}')
print(f'波长步进: {d_wl*1000:.1f} pm')
print(f'波长范围: {wl.min():.1f} ~ {wl.max():.1f} nm')

if n == 1:
    s = savgol_filter(i, 11, 2)
    print(f'\n强度范围: {i.min():.2f} ~ {i.max():.2f} dBm')
    print(f'动态范围: {i.max()-i.min():.1f} dB')

    # 检查FP条纹（FFT分析）
    s2 = savgol_filter(i, 5, 1)
    fft_abs = np.abs(fft(s2 - s2.mean()))
    fft_abs[0] = 0
    freq = np.fft.fftfreq(len(fft_abs), d=d_wl)
    pos = freq > 0
    best = np.argmax(fft_abs[pos])
    fsr_nm = 1.0 / freq[pos][best]
    fsr_ghz = 299792.458 / 1555**2 * fsr_nm
    fft_snr = fft_abs[pos][best] / np.median(fft_abs[pos])

    print(f'\n[FFT周期分析]')
    print(f'  最强周期: freq={freq[pos][best]:.2f}/nm')
    print(f'  FSR ~ {fsr_ghz:.1f} GHz ({fsr_nm*1000:.0f} pm)')
    print(f'  FFT峰噪比: {fft_snr:.1f}', end='')
    if fft_snr > 5:
        print(' → 条纹清晰')
    elif fft_snr > 2:
        print(' → 条纹一般')
    else:
        print(' → 无显著条纹')

    # 噪声水平
    gradient = np.abs(np.gradient(s2))
    noise = np.percentile(gradient[gradient > gradient.min()], 15)
    print(f'\n[噪声水平]')
    print(f'  梯度p15: {noise:.4f} dBm/pt (噪声底限)')
    print(f'  梯度均值: {gradient.mean():.4f} dBm/pt')
    print(f'  SNR(信号/噪声): {(i.max()-i.min())/noise:.0f}')

    # 局部极值统计
    # 检查是否有低频包络（Sagnac 调制）
    print(f'\n[光谱形状]')
    pk,_ = find_peaks(s, prominence=0.2)
    tr,_ = find_peaks(-s, prominence=0.2)
    print(f'  局部峰数: {len(pk)}')
    print(f'  局部谷数: {len(tr)}')

elif n > 1:
    # 多次扫描
    matrix = np.zeros((n, pts))
    for j in range(n):
        matrix[j] = i[edges[j]:edges[j+1]]
    avg = matrix.mean(axis=0)
    std_scan = matrix.std(axis=0)
    std_mean = std_scan.mean()

    print(f'\n扫描次数: {n}')
    print(f'扫描间噪声: {std_mean:.3f} dBm')
    same = np.allclose(matrix[0], matrix[-1])
    print(f'首尾扫描相同? {same}')

    corr1 = np.corrcoef(matrix[0], matrix[-1])[0, 1]
    print(f'首尾相关系数: r={corr1:.4f}')

    # FFT
    avg_s = savgol_filter(avg, 11, 2)
    fft_abs = np.abs(fft(avg_s - avg_s.mean()))
    fft_abs[0] = 0
    freq = np.fft.fftfreq(len(fft_abs), d=d_wl)
    pos = freq > 0
    best = np.argmax(fft_abs[pos])
    fsr_nm = 1.0 / freq[pos][best]
    fsr_ghz = 299792.458 / 1555**2 * fsr_nm
    fft_snr = fft_abs[pos][best] / np.median(fft_abs[pos])

    print(f'\nFFT分析:')
    print(f'  FSR ~ {fsr_ghz:.1f} GHz ({fsr_nm*1000:.0f} pm)')
    print(f'  FFT峰噪比: {fft_snr:.1f}', end='')
    if fft_snr > 5:
        print(' → 条纹清晰')
    elif fft_snr > 2:
        print(' → 条纹一般')
    else:
        print(' → 无显著条纹')

print(f'\n文件大小: 31.6 KB')

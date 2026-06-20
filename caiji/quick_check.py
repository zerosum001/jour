import csv, numpy as np
from scipy.signal import savgol_filter, find_peaks, correlate
from scipy.fft import fft

files = [
    'spectrum_24.9C_0.0mm.csv',
    'spectrum_24.9C_0.02mm.csv',
    'spectrum_25.0C_0.04mm.csv',
    'spectrum_24.95C_0.06mm.csv',
    'spectrum_24.9C_0.08mm.csv',
    'spectrum_24.95C_0.1mm.csv',
    'spectrum_25.75C_0.12mm.csv',
    'spectrum_25.0C_0.14mm.csv',
    'spectrum_24.95C_0.16mm.csv',
    'spectrum_24.95C_0.18mm.csv',
    'spectrum_24.9C_0.2mm.csv',
]

avgs = []
for fn in files:
    wl, ii = [], []
    with open(fn) as f:
        next(f)
        for r in csv.reader(f): wl.append(float(r[0])); ii.append(float(r[1]))
    wl = np.array(wl); ii = np.array(ii)
    e = [0]
    for j in range(1, len(wl)):
        if wl[j] < wl[j-1]: e.append(j)
    e.append(len(wl))
    n = len(e)-1; pts = e[1]-e[0]; d_wl = np.mean(np.diff(wl[:pts]))

    matrix = np.zeros((n, pts))
    for j in range(n): matrix[j] = ii[e[j]:e[j+1]]
    avg = matrix.mean(axis=0)
    std_mean = matrix.std(axis=0).mean()
    r01 = np.corrcoef(matrix[0], matrix[1])[0,1]
    r0n = np.corrcoef(matrix[0], matrix[-1])[0,1]
    drift = matrix.mean(axis=1)[-1] - matrix.mean(axis=1)[0]

    s = savgol_filter(avg, 11, 2)
    fft_abs = np.abs(fft(s - s.mean())); fft_abs[0]=0
    freq = np.fft.fftfreq(len(fft_abs), d=d_wl)
    best = np.argmax(fft_abs[freq>0])
    fft_snr = fft_abs[freq>0][best] / np.median(fft_abs[freq>0])
    sagnac_peak = wl[:pts][savgol_filter(avg,101,2).argmax()]

    label = fn.replace('spectrum_', '').replace('.csv', '')
    tag = "OK" if std_mean<3 and r0n>0.4 and fft_snr>10 else "WARN"
    print(f"[{tag}] {label:<16} n={n}  noise={std_mean:.2f}dBm  r1→2={r01:.3f}  "
          f"r1→last={r0n:.3f}  drift={drift:.3f}  FFT={fft_snr:.0f}  "
          f"Sagnac={sagnac_peak:.1f}nm  pk={avg.max():.0f}dBm")
    avgs.append(avg)

# 多路交叉相关
w = wl[:pts]

# 所有谱去均值
sigs = [savgol_filter(a,7,2) for a in avgs]
for s in sigs: s -= s.mean()
def shift_pm(a,b):
    c=correlate(a,b,mode='same'); return (np.argmax(c)-len(c)//2)*d_wl*1000

for i in range(len(sigs)-1):
    print(f"inter-corr {i*2:02d}->{i*2+2:02d}mm: {shift_pm(sigs[i],sigs[i+1]):+6.0f} pm")
print(f"total 0->{(len(sigs)-1)*2:02d}mm: {shift_pm(sigs[0],sigs[-1]):+6.0f} pm")

# Sagnac峰
p=[w[savgol_filter(a,101,2).argmax()] for a in avgs]
labels = [f'{i*2/100:.2f}' for i in range(len(p))]
for i,lbl in enumerate(labels):
    d = abs(p[i]-p[i-1])*1000 if i>0 else 0
    print(f"Sagnac {lbl}mm: {p[i]:.1f} nm" + (f"  Δ={d:.0f}pm" if i>0 else ""))

print(f"总漂移: {abs(p[-1]-p[0])*1000:.0f} pm")

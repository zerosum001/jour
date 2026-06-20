import csv, numpy as np, os, re
from scipy.signal import savgol_filter

SRC = r"E:\claude\jour\26 06 15\26 06 15"
files = sorted([f for f in os.listdir(SRC) if f.endswith('.csv')])

print(f"文件数: {len(files)}")
print()

# 取第一个文件看结构
wl, ii = [], []
with open(os.path.join(SRC, files[0])) as f:
    next(f)
    for r in csv.reader(f): wl.append(float(r[0])); ii.append(float(r[1]))
wl=np.array(wl); ii=np.array(ii)

e=[0]
for j in range(1,len(wl)):
    if wl[j]<wl[j-1]: e.append(j)
e.append(len(wl))
n=len(e)-1; pts=e[1]-e[0]; d_wl=np.mean(np.diff(wl[:pts]))

print(f"每文件: {n}次 × {pts}点 = {len(wl)}行")
print(f"步进: {d_wl*1000:.0f} pm, 波长: {wl[:pts].min():.1f}~{wl[:pts].max():.1f} nm")

# 快速质量检查：每个文件的前3个指标
print(f"\n{'位移':<8} {'噪声':<8} {'r1→2':<8} {'Sagnac峰':<12} {'pk(dBm)':<10} {'状态'}")
print("-"*60)
for fn in files[:12]:  # 前12个
    wl,ii=[],[]
    with open(os.path.join(SRC, fn)) as f:
        next(f)
        for r in csv.reader(f): wl.append(float(r[0])); ii.append(float(r[1]))
    wl=np.array(wl); ii=np.array(ii)
    e=[0]
    for j in range(1,len(wl)): 
        if wl[j]<wl[j-1]: e.append(j)
    e.append(len(wl)); pts=e[1]-e[0]; n=len(e)-1; w=wl[:pts]
    m=np.zeros((n,pts))
    for j in range(n): m[j]=ii[e[j]:e[j+1]]
    avg=m.mean(axis=0); std=m.std(axis=0).mean()
    r01=np.corrcoef(m[0],m[1])[0,1]
    r0n=np.corrcoef(m[0],m[-1])[0,1]
    disp=float(re.search(r'\(([\d.]+)mm\)',fn).group(1))
    sagnac=w[savgol_filter(avg,101,2).argmax()]
    tag="OK" if std<3 and r0n>0.4 else ("WARN" if std<5 and r0n>0.2 else "BAD")
    print(f"{disp:.2f}mm   {std:.2f}dBm   {r01:.3f}    {sagnac:.1f}nm   {avg.max():.0f}dBm    [{tag}]")

# 检查100次扫描是否相同
print(f"\n100次扫描检查:")
with open(os.path.join(SRC, files[0])) as f:
    next(f)
    for r in csv.reader(f): wl.append(float(r[0])); ii.append(float(r[1]))
wl=np.array(wl); ii=np.array(ii)
e=[0]
for j in range(1,len(wl)):
    if wl[j]<wl[j-1]: e.append(j)
m=np.zeros((100,pts))
for j in range(100): m[j]=ii[e[j]:e[j+1]]
same=np.allclose(m[0],m[1])
print(f"  扫描1 vs 扫描2 完全一致? {same}")
same_all=all(np.allclose(m[0],m[j]) for j in range(1,10))
print(f"  前10次扫描全部一致? {same_all}")
if same_all:
    print(f"  >>> 100次扫描完全相同，是重复数据")
    total_samples = len(files)  # 每个文件只有1个有效样本
else:
    total_samples = len(files) * 100
print(f"\n有效样本数: {total_samples} (21位点 × 1扫描)")

"""
从 Sagnac 数据中提取高质量扫描（高相关性部分）
分析显示：扫描1-30之间相关性较好，之后逐渐去相关
策略：取前30次扫描重新保存为精简CSV
"""

import csv
import numpy as np
import os

SRC_DIR = r"e:\claude\jour\26 06 09\26 06 09"
DST_DIR = r"e:\claude\jour\26 06 09\26 06 09"

files = sorted([f for f in os.listdir(SRC_DIR) if f.endswith('.csv')])
BEST_N = 30  # 保留前30次高相关性扫描

print(f"从每文件取前 {BEST_N} 次扫描\n")

for fname in files:
    wl_raw, i_raw = [], []
    fpath = os.path.join(SRC_DIR, fname)
    with open(fpath) as f:
        next(f)
        for row in csv.reader(f):
            wl_raw.append(float(row[0]))
            i_raw.append(float(row[1]))
    wl_raw = np.array(wl_raw)
    i_raw = np.array(i_raw)

    # 找扫描边界
    edges = [0]
    for j in range(1, len(wl_raw)):
        if wl_raw[j] < wl_raw[j - 1]:
            edges.append(j)
    edges.append(len(wl_raw))
    n_scans = len(edges) - 1
    pts = edges[1] - edges[0]

    # 只取前 BEST_N 次扫描
    keep_edges = edges[:BEST_N + 1]
    keep_data = []
    for j in range(BEST_N):
        segment_wl = wl_raw[keep_edges[j]:keep_edges[j + 1]]
        segment_i = i_raw[keep_edges[j]:keep_edges[j + 1]]
        for k in range(len(segment_wl)):
            keep_data.append([segment_wl[k], segment_i[k]])

    # 保存
    out_name = fname.replace('.csv', f'_best{BEST_N}.csv')
    out_path = os.path.join(DST_DIR, out_name)
    with open(out_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Wavelength (nm)', 'Intensity (dBm)'])
        writer.writerows(keep_data)

    print(f"  {fname}")
    print(f"    原始: {n_scans}次×{pts}点 = {len(wl_raw)}行")
    print(f"    精简: {BEST_N}次×{pts}点 = {len(keep_data)}行")
    print(f"    → {out_name}\n")

print("完成！")

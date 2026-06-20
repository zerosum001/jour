# Sagnac 光纤位移传感与深度学习预测

基于 Sagnac 干涉仪 + FP 腔的光纤位移传感系统，利用 1D-ResCNN 等深度学习模型从光谱数据中预测位移量。

## 实验系统

```
宽谱光源 → 2×2环形器 → Sagnac干涉仪 → FP腔 → OSA (MS9740A)
```

- **光谱仪**: MS9740A（以太网连接，VISA 控制）
- **波长范围**: 1545–1565 nm（或 1546.5–1576.5 nm）
- **分辨率**: 0.03 nm
- **传感变量**: 位移台 0 ~ 0.50 mm

## 项目结构

```
├── caiji/                  # 数据采集程序
│   ├── main.py             # 主采集脚本（VISA 控制 MS9740A）
│   ├── check_quality.py    # 数据质量检查
│   └── quick_check.py      # 快速查看
│
├── claude/                 # 辅助脚本
│   ├── acquire_spectrum.py # 光谱采集
│   ├── plot_spectrum.py    # 光谱可视化
│   ├── reverse_spectrum.py # 光谱反演
│   └── check_visa.py       # VISA 连接测试
│
├── 26 05 11/               # 实验数据（日期命名）
│   └── spectrum_data*.csv
│
├── 26 06 06/               # 光谱分析
│   └── analyze_fsr.py      # FSR / 峰值分析
│
├── 26 06 09/               # ML v1~v2（6 位点 × 100 次）
│   ├── v1_full100/         # 1D-ResCNN v1（全量 100 次扫描）
│   └── v2_best30/          # 1D-ResCNN v2（筛选 30 次）
│
├── 26 06 10/               # ML v3~v4（11 位点 + 数据增强）
│
├── 26 06 15/               # ML v5~v7（21 位点 + 跨数据集 + 多切片）
│
└── 26 06 20/               # ML v8（51 位点 × 100 次 = 5100 样本）
    └── v8_51pts/           # 7 模型对比（ResCNN / LSTM / SVR / GBM 等）
```

## 模型版本演进

| 版本 | 位点数 | 样本数 | 关键改进 |
|------|--------|--------|----------|
| v1 | 6 | 600 | 基线 1D-ResCNN |
| v2 | 6 | 180 | 筛选高相关扫描 |
| v3 | 11 | 1100 | 更多位点 |
| v4 | 11 | 1100+ | 数据增强 |
| v5 | 21 | 2100 | 21 位点 |
| v6 | 21 | - | 跨数据集测试 |
| v7 | 21 | - | 多切片融合 |
| v8 | 51 | 5100 | 全量程 7 模型对比 |

## 环境依赖

```bash
pip install torch numpy matplotlib scikit-learn scipy pyvisa
```

## 使用方法

### 1. 数据采集

```bash
cd caiji
python main.py
# 输入位移值和扫描次数即可采集
```

### 2. 运行模型

```bash
cd "26 06 20/v8_51pts"
python compare_v8.py
```

输出 `model_comparison.csv` 和可视化图表（`.png`）。

## 采光谱参数

- 采样点数: 2001 点/扫描
- 波长步进: ~10 pm
- 扫描次数: 100 次/位移点

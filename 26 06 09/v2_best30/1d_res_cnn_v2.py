"""
1D-RES-CNN 用于 FP 腔 + Sagnac 干涉位移传感
==============================================
实验：宽谱光源 → 2×2环形器 → Sagnac → FP腔 → OSA
变量：位移台 0 ~ 0.10 mm，步进 0.02 mm（6 个位置）
每位置 30 次扫描（取高相关性前30次），每次 2001 个波长点（1545-1565 nm，10 pm步进）

模型：1D Residual CNN 回归预测位移量
"""

import os, re, csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.signal import savgol_filter

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"设备: {device}")

# ============================================================
# Part 1: 数据加载
# ============================================================
DATA_DIR = r"E:\claude\jour\26 06 09\26 06 09"

def load_file(filepath):
    """加载一个CSV文件，返回 100×2001 的矩阵（100次扫描，每次2001点）"""
    wl_raw, i_raw = [], []
    with open(filepath, 'r') as f:
        next(f)  # skip header
        for row in csv.reader(f):
            wl_raw.append(float(row[0]))
            i_raw.append(float(row[1]))
    wl_raw = np.array(wl_raw)
    i_raw = np.array(i_raw)

    # 找扫描周期边界
    edges = [0]
    for j in range(1, len(wl_raw)):
        if wl_raw[j] < wl_raw[j - 1]:
            edges.append(j)
    edges.append(len(wl_raw))
    n_scans = len(edges) - 1
    pts_per_scan = edges[1] - edges[0]

    matrix = np.zeros((n_scans, pts_per_scan))
    for j in range(n_scans):
        matrix[j] = i_raw[edges[j]:edges[j + 1]]

    wavelength = wl_raw[:pts_per_scan]
    return wavelength, matrix

def extract_displacement(filename):
    """从文件名提取位移值"""
    m = re.search(r'\(([\d.]+)mm\)', filename)
    return float(m.group(1)) if m else None

# 加载所有数据
print("\n加载数据...")
all_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('_best30.csv')])

wavelengths = None
X_list, y_list = [], []
displacements = []

for fname in all_files:
    fpath = os.path.join(DATA_DIR, fname)
    disp = extract_displacement(fname)
    wl, matrix = load_file(fpath)

    if wavelengths is None:
        wavelengths = wl

    for scan in matrix:
        X_list.append(scan)
        y_list.append(disp)
    displacements.append(disp)
    print(f"  {fname:<50} 位移={disp:.2f}mm  扫描={matrix.shape[0]}次")

X = np.array(X_list)   # (600, 2001)
y = np.array(y_list)   # (600,)

print(f"\n总样本: {X.shape[0]}, 每样本点数: {X.shape[1]}")
print(f"位移范围: {y.min():.2f} ~ {y.max():.2f} mm")
print(f"位移类别: {sorted(set(y))}")

# ============================================================
# Part 2: 预处理
# ============================================================
# 降采样：2001 → 501 (每4个点取1个)，减少模型参数
downsample_factor = 4
X_ds = X[:, ::downsample_factor]  # (N, 501)
wl_ds = wavelengths[::downsample_factor]

# 对每条光谱做零均值归一化
scaler = StandardScaler()
X_ds_scaled = scaler.fit_transform(X_ds)

# 添加 channel 维度: (600, 501) → (600, 1, 501)
X_ds_scaled = X_ds_scaled.reshape(-1, 1, X_ds.shape[1])

# 划分训练/验证/测试集
X_temp, X_test, y_temp, y_test = train_test_split(
    X_ds_scaled, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)

print(f"\n数据集划分:")
print(f"  训练集: {X_train.shape[0]} 样本")
print(f"  验证集: {X_val.shape[0]} 样本")
print(f"  测试集: {X_test.shape[0]} 样本")

# Tensor
X_train_t = torch.tensor(X_train, dtype=torch.float32)
y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
X_val_t = torch.tensor(X_val, dtype=torch.float32)
y_val_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
X_test_t = torch.tensor(X_test, dtype=torch.float32)
y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=16, shuffle=True)
val_loader = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=16)

# ============================================================
# Part 3: 1D Residual CNN 模型
# ============================================================

class ResidualBlock1D(nn.Module):
    """1D 残差块"""
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # shortcut 分支，匹配维度
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += identity
        out = self.relu(out)
        return out


class ResCNN1D(nn.Module):
    """1D Residual CNN — 输入光谱 → 输出位移（回归）"""
    def __init__(self, input_length=501, base_channels=16):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )  # 输出长度 = (input_length/2)/2 ≈ input_length/4

        # 计算各层长度
        L = input_length
        L = (L + 1) // 2  # stride 2 conv
        L = (L + 1) // 2  # maxpool stride 2

        # Residual stages
        self.layer1 = self._make_layer(base_channels, base_channels * 2, 2, stride=2)
        L = (L + 1) // 2

        self.layer2 = self._make_layer(base_channels * 2, base_channels * 4, 2, stride=2)
        L = (L + 1) // 2

        self.layer3 = self._make_layer(base_channels * 4, base_channels * 8, 2, stride=2)
        L = (L + 1) // 2

        # Global Average Pooling + FC
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(base_channels * 8, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )

    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = [ResidualBlock1D(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks):
            layers.append(ResidualBlock1D(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x


input_len = X_ds_scaled.shape[2]
model = ResCNN1D(input_length=input_len, base_channels=16).to(device)

# 统计参数量
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n模型参数: 总 {total_params:,} / 可训练 {trainable_params:,}")

# 测试前向传播
dummy = torch.randn(4, 1, input_len).to(device)
with torch.no_grad():
    out = model(dummy)
print(f"输入形状: {dummy.shape} → 输出形状: {out.shape}")
print(model)

# ============================================================
# Part 4: 训练
# ============================================================
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min',
                                                  factor=0.5, patience=25)

epochs = 200
train_losses, val_losses = [], []

print(f"\n开始训练 ({epochs} epochs)...")
best_val_loss = float('inf')
best_model_state = None

for epoch in range(epochs):
    # 训练
    model.train()
    train_loss = 0
    for Xb, yb in train_loader:
        Xb, yb = Xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(Xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * Xb.size(0)
    train_loss /= len(train_loader.dataset)

    # 验证
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for Xb, yb in val_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            pred = model(Xb)
            loss = criterion(pred, yb)
            val_loss += loss.item() * Xb.size(0)
    val_loss /= len(val_loader.dataset)

    scheduler.step(val_loss)
    train_losses.append(train_loss)
    val_losses.append(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = model.state_dict().copy()

    if epoch % 25 == 0 or epoch == epochs - 1:
        rmse_train = np.sqrt(train_loss) * 1000  # um
        rmse_val = np.sqrt(val_loss) * 1000
        print(f"  Epoch {epoch:3d} | Train Loss={train_loss:.6f} (RMSE={rmse_train:.1f} um) | "
              f"Val Loss={val_loss:.6f} (RMSE={rmse_val:.1f} um)")

# 恢复最佳模型
model.load_state_dict(best_model_state)

# ============================================================
# Part 5: 测试评估
# ============================================================
model.eval()
with torch.no_grad():
    y_pred_test = model(X_test_t.to(device)).cpu().numpy().flatten()
    y_pred_train = model(X_train_t.to(device)).cpu().numpy().flatten()

y_test_np = y_test
y_train_np = y_train

test_rmse = np.sqrt(np.mean((y_pred_test - y_test_np) ** 2))
test_mae = np.mean(np.abs(y_pred_test - y_test_np))

print(f"\n{'='*60}")
print(f"测试集结果：")
print(f"  RMSE: {test_rmse*1000:.2f} um")
print(f"  MAE:  {test_mae*1000:.2f} um")
print(f"  R2:   {1 - np.sum((y_test_np-y_pred_test)**2) / np.sum((y_test_np-y_test_np.mean())**2):.4f}")
print(f"{'='*60}")

# ============================================================
# Part 6: 可视化
# ============================================================
OUT_DIR = r"E:\claude\jour\26 06 09\v2_best30"

# --- 图1: 6个位移下的平均光谱 ---
fig1, ax1 = plt.subplots(figsize=(16, 6))
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(all_files)))
for fname, disp, c in zip(all_files, displacements, colors):
    wl, mat = load_file(os.path.join(DATA_DIR, fname))
    avg_scan = mat.mean(axis=0)
    avg_smooth = savgol_filter(avg_scan, 21, 3)
    ax1.plot(wl, avg_smooth, linewidth=1, color=c, label=f'{disp:.2f} mm')
ax1.set_xlabel("波长 (nm)", fontsize=12)
ax1.set_ylabel("强度 (dBm)", fontsize=12)
ax1.set_title("不同位移下的光谱（100次平均）", fontsize=14, fontweight='bold')
ax1.legend(title="位移台位置", fontsize=9, ncol=3)
ax1.grid(True, alpha=0.3)
fig1.tight_layout()
fig1.savefig(os.path.join(OUT_DIR, "displacement_spectra.png"), dpi=200)
print("\n已保存: displacement_spectra.png")

# --- 图2: 局部放大 FP 干涉峰 ---
fig2, ax2 = plt.subplots(figsize=(16, 5))
for fname, disp, c in zip(all_files, displacements, colors):
    wl, mat = load_file(os.path.join(DATA_DIR, fname))
    avg_scan = mat.mean(axis=0)
    avg_smooth = savgol_filter(avg_scan, 21, 3)
    mask = (wl >= 1557) & (wl <= 1562)
    ax2.plot(wl[mask], avg_smooth[mask], linewidth=1.2, color=c,
             label=f'{disp:.2f} mm')
ax2.set_xlabel("波长 (nm)", fontsize=12)
ax2.set_ylabel("强度 (dBm)", fontsize=12)
ax2.set_title("FP 干涉峰局部放大（1557-1562 nm）—— 随位移漂移", fontsize=14, fontweight='bold')
ax2.legend(fontsize=9, ncol=3)
ax2.grid(True, alpha=0.3)
fig2.tight_layout()
fig2.savefig(os.path.join(OUT_DIR, "displacement_zoom.png"), dpi=200)
print("已保存: displacement_zoom.png")

# --- 图3: 训练曲线 ---
fig3, ax3 = plt.subplots(figsize=(10, 5))
ax3.plot(train_losses, linewidth=1.2, color='#1f77b4', label='训练损失')
ax3.plot(val_losses, linewidth=1.2, color='#d62728', label='验证损失')
ax3.set_xlabel("Epoch", fontsize=12)
ax3.set_ylabel("MSE Loss", fontsize=12)
ax3.set_title("训练曲线", fontsize=14, fontweight='bold')
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3)
ax3.set_yscale('log')
fig3.tight_layout()
fig3.savefig(os.path.join(OUT_DIR, "training_curve.png"), dpi=200)
print("已保存: training_curve.png")

# --- 图4: 预测 vs 真实 ---
fig4, ax4 = plt.subplots(figsize=(8, 7))

# 合并所有预测
with torch.no_grad():
    y_pred_all = model(torch.tensor(X_ds_scaled, dtype=torch.float32).to(device)).cpu().numpy().flatten()

for disp_val in sorted(set(y)):
    mask = y == disp_val
    preds = y_pred_all[mask]
    mean_pred = preds.mean()
    std_pred = preds.std()
    ax4.errorbar(disp_val, mean_pred * 1000, yerr=std_pred * 1000,
                 fmt='o', capsize=4, capthick=2, markersize=8,
                 color='#d62728', elinewidth=1.5)
    ax4.scatter(np.full_like(preds, disp_val) * 1000, preds * 1000,
                alpha=0.3, s=20, color='#1f77b4')

# 理想线
lims = [min(y) * 1000 - 5, max(y) * 1000 + 5]
ax4.plot(lims, lims, 'k--', linewidth=1, alpha=0.5, label='y=x')
ax4.set_xlabel("真实位移 (um)", fontsize=12)
ax4.set_ylabel("预测位移 (um)", fontsize=12)
ax4.set_title(f"预测 vs 真实 (RMSE={test_rmse*1000:.1f} um)", fontsize=14, fontweight='bold')
ax4.legend(fontsize=10)
ax4.grid(True, alpha=0.3)
fig4.tight_layout()
fig4.savefig(os.path.join(OUT_DIR, "pred_vs_true.png"), dpi=200)
print("已保存: pred_vs_true.png")

# --- 图5: 每个位移下的残差分 ---
fig5, ax5 = plt.subplots(figsize=(10, 5))
disps_all = y
residuals = (y_pred_all - y) * 1000  # um
for disp_val in sorted(set(disps_all)):
    mask = disps_all == disp_val
    ax5.scatter(np.full(mask.sum(), disp_val * 1000),
                residuals[mask], alpha=0.5, s=25,
                label=f'{disp_val*1000:.0f} um')
ax5.axhline(0, color='black', linestyle='--', linewidth=0.8)
ax5.set_xlabel("真实位移 (um)", fontsize=12)
ax5.set_ylabel("残差 (um)", fontsize=12)
ax5.set_title(f"预测残差分布 (Mean+-Std = {residuals.mean():.1f}+-{residuals.std():.1f} um)",
              fontsize=14, fontweight='bold')
ax5.legend(fontsize=8, ncol=3)
ax5.grid(True, alpha=0.3)
fig5.tight_layout()
fig5.savefig(os.path.join(OUT_DIR, "residuals.png"), dpi=200)
print("已保存: residuals.png")

print(f"\n所有结果保存到: {OUT_DIR}")
print("完成！")

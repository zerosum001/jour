"""
1D-RES-CNN - v1 版本（100次全量扫描）
==============================================
实验：宽谱光源 → 2×2环形器 → Sagnac → FP腔 → OSA
变量：位移台 0 ~ 0.10 mm，步进 0.02 mm（6 个位置）
每位置 100 次扫描，每次 2001 个波长点（1545-1565 nm，10 pm步进）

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

DATA_DIR = r"E:\claude\jour\26 06 09\26 06 09"
OUT_DIR  = r"E:\claude\jour\26 06 09\v1_full100"

def load_file(filepath):
    wl_raw, i_raw = [], []
    with open(filepath, 'r') as f:
        next(f)
        for row in csv.reader(f):
            wl_raw.append(float(row[0])); i_raw.append(float(row[1]))
    wl_raw = np.array(wl_raw); i_raw = np.array(i_raw)
    edges = [0]
    for j in range(1, len(wl_raw)):
        if wl_raw[j] < wl_raw[j-1]: edges.append(j)
    edges.append(len(wl_raw))
    n_scans, pts = len(edges) - 1, edges[1] - edges[0]
    matrix = np.zeros((n_scans, pts))
    for j in range(n_scans):
        matrix[j] = i_raw[edges[j]:edges[j+1]]
    return wl_raw[:pts], matrix

def extract_displacement(filename):
    m = re.search(r'\(([\d.]+)mm\)', filename)
    return float(m.group(1)) if m else None

print("\n加载数据...")
all_files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('.csv') and '_best' not in f])

wavelengths, X_list, y_list, displacements = None, [], [], []
for fname in all_files:
    fpath = os.path.join(DATA_DIR, fname)
    disp = extract_displacement(fname)
    wl, matrix = load_file(fpath)
    if wavelengths is None: wavelengths = wl
    for scan in matrix: X_list.append(scan); y_list.append(disp)
    displacements.append(disp)
    print(f"  {fname:<50} 位移={disp:.2f}mm  扫描={matrix.shape[0]}次")

X = np.array(X_list); y = np.array(y_list)
print(f"\n总样本: {X.shape[0]}, 每样本点数: {X.shape[1]}")

downsample_factor = 4
X_ds = X[:, ::downsample_factor]; wl_ds = wavelengths[::downsample_factor]
scaler = StandardScaler()
X_ds_scaled = scaler.fit_transform(X_ds)
X_ds_scaled = X_ds_scaled.reshape(-1, 1, X_ds.shape[1])

X_temp, X_test, y_temp, y_test = train_test_split(X_ds_scaled, y, test_size=0.15, random_state=42, stratify=y)
X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.176, random_state=42, stratify=y_temp)
print(f"\n数据集划分: 训练={X_train.shape[0]} 验证={X_val.shape[0]} 测试={X_test.shape[0]}")

X_train_t = torch.tensor(X_train, dtype=torch.float32); y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1,1)
X_val_t   = torch.tensor(X_val,   dtype=torch.float32); y_val_t   = torch.tensor(y_val,   dtype=torch.float32).view(-1,1)
X_test_t  = torch.tensor(X_test,  dtype=torch.float32); y_test_t  = torch.tensor(y_test,  dtype=torch.float32).view(-1,1)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val_t,   y_val_t),   batch_size=32)

# ---- 模型 ----
class ResidualBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, 3, stride, 1, bias=False); self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, 3, 1, 1, bias=False); self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride, bias=False), nn.BatchNorm1d(out_ch))
    def forward(self, x):
        identity = self.shortcut(x); out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out)); out += identity; return self.relu(out)

class ResCNN1D(nn.Module):
    def __init__(self, input_length=501, base_channels=16):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, base_channels, 7, 2, 3, bias=False), nn.BatchNorm1d(base_channels),
            nn.ReLU(inplace=True), nn.MaxPool1d(3, 2, 1))
        self.layer1 = self._make_layer(base_channels, base_channels*2, 2, stride=2)
        self.layer2 = self._make_layer(base_channels*2, base_channels*4, 2, stride=2)
        self.layer3 = self._make_layer(base_channels*4, base_channels*8, 2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(base_channels*8, 64),
                                nn.ReLU(inplace=True), nn.Dropout(0.2), nn.Linear(64, 1))
    def _make_layer(self, in_ch, out_ch, blocks, stride):
        layers = [ResidualBlock1D(in_ch, out_ch, stride=stride)]
        for _ in range(1, blocks): layers.append(ResidualBlock1D(out_ch, out_ch, stride=1))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.stem(x); x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        return self.fc(self.gap(x).squeeze(-1))

input_len = X_ds_scaled.shape[2]
model = ResCNN1D(input_length=input_len, base_channels=16).to(device)
print(f"\n模型参数: {sum(p.numel() for p in model.parameters()):,}")

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=15)

epochs = 80
train_losses, val_losses = [], []
best_val_loss = float('inf'); best_model_state = None

print(f"\n开始训练 ({epochs} epochs)...")
for epoch in range(epochs):
    model.train(); train_loss = 0
    for Xb, yb in train_loader:
        Xb, yb = Xb.to(device), yb.to(device); optimizer.zero_grad()
        loss = criterion(model(Xb), yb); loss.backward(); optimizer.step()
        train_loss += loss.item() * Xb.size(0)
    train_loss /= len(train_loader.dataset)
    model.eval(); val_loss = 0
    with torch.no_grad():
        for Xb, yb in val_loader:
            Xb, yb = Xb.to(device), yb.to(device); val_loss += criterion(model(Xb), yb).item() * Xb.size(0)
    val_loss /= len(val_loader.dataset)
    scheduler.step(val_loss)
    train_losses.append(train_loss); val_losses.append(val_loss)
    if val_loss < best_val_loss: best_val_loss = val_loss; best_model_state = model.state_dict().copy()
    if epoch % 20 == 0 or epoch == epochs-1:
        print(f"  Epoch {epoch:3d} | Train Loss={train_loss:.6f} (RMSE={np.sqrt(train_loss)*1000:.1f} um) | Val Loss={val_loss:.6f} (RMSE={np.sqrt(val_loss)*1000:.1f} um)")

model.load_state_dict(best_model_state)

# 测试
model.eval()
with torch.no_grad():
    y_pred_test = model(X_test_t.to(device)).cpu().numpy().flatten()
test_rmse = np.sqrt(np.mean((y_pred_test - y_test)**2)); test_mae = np.mean(np.abs(y_pred_test - y_test))
print(f"\n测试集: RMSE={test_rmse*1000:.2f} um, MAE={test_mae*1000:.2f} um, R2={1-np.sum((y_test-y_pred_test)**2)/np.sum((y_test-y_test.mean())**2):.4f}")

# 可视化
os.makedirs(OUT_DIR, exist_ok=True)

# 图1: 光谱对比
fig1, ax1 = plt.subplots(figsize=(16, 6))
colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(all_files)))
for fname, disp, c in zip(all_files, displacements, colors):
    wl, mat = load_file(os.path.join(DATA_DIR, fname))
    avg_smooth = savgol_filter(mat.mean(axis=0), 21, 3)
    ax1.plot(wl, avg_smooth, lw=1, color=c, label=f'{disp:.2f} mm')
ax1.set_xlabel("波长 (nm)", fontsize=12); ax1.set_ylabel("强度 (dBm)", fontsize=12)
ax1.set_title("不同位移下的光谱（100次平均）- v1", fontsize=14, fontweight='bold')
ax1.legend(title="位移台位置", fontsize=9, ncol=3); ax1.grid(True, alpha=0.3)
fig1.tight_layout(); fig1.savefig(os.path.join(OUT_DIR, "displacement_spectra.png"), dpi=200)

# 图2: 局部放大
fig2, ax2 = plt.subplots(figsize=(16, 5))
for fname, disp, c in zip(all_files, displacements, colors):
    wl, mat = load_file(os.path.join(DATA_DIR, fname))
    avg_smooth = savgol_filter(mat.mean(axis=0), 21, 3)
    mask = (wl >= 1557) & (wl <= 1562)
    ax2.plot(wl[mask], avg_smooth[mask], lw=1.2, color=c, label=f'{disp:.2f} mm')
ax2.set_xlabel("波长 (nm)", fontsize=12); ax2.set_ylabel("强度 (dBm)", fontsize=12)
ax2.set_title("FP 干涉峰局部放大（1557-1562 nm）- v1", fontsize=14, fontweight='bold')
ax2.legend(fontsize=9, ncol=3); ax2.grid(True, alpha=0.3)
fig2.tight_layout(); fig2.savefig(os.path.join(OUT_DIR, "displacement_zoom.png"), dpi=200)

# 图3: 训练曲线
fig3, ax3 = plt.subplots(figsize=(10, 5))
ax3.plot(train_losses, lw=1.2, color='#1f77b4', label='训练损失')
ax3.plot(val_losses, lw=1.2, color='#d62728', label='验证损失')
ax3.set_xlabel("Epoch", fontsize=12); ax3.set_ylabel("MSE Loss", fontsize=12)
ax3.set_title("训练曲线 - v1", fontsize=14, fontweight='bold')
ax3.legend(fontsize=11); ax3.grid(True, alpha=0.3); ax3.set_yscale('log')
fig3.tight_layout(); fig3.savefig(os.path.join(OUT_DIR, "training_curve.png"), dpi=200)

# 图4: 预测 vs 真实
fig4, ax4 = plt.subplots(figsize=(8, 7))
with torch.no_grad():
    y_pred_all = model(torch.tensor(X_ds_scaled, dtype=torch.float32).to(device)).cpu().numpy().flatten()
for disp_val in sorted(set(y)):
    mask = y == disp_val; preds = y_pred_all[mask]
    ax4.errorbar(disp_val, preds.mean()*1000, yerr=preds.std()*1000, fmt='o', capsize=4, markersize=8, color='#d62728')
    ax4.scatter(np.full_like(preds, disp_val)*1000, preds*1000, alpha=0.3, s=20, color='#1f77b4')
lims = [min(y)*1000-5, max(y)*1000+5]
ax4.plot(lims, lims, 'k--', lw=1, alpha=0.5, label='y=x')
ax4.set_xlabel("真实位移 (um)", fontsize=12); ax4.set_ylabel("预测位移 (um)", fontsize=12)
ax4.set_title(f"预测 vs 真实 (RMSE={test_rmse*1000:.1f} um) - v1", fontsize=14, fontweight='bold')
ax4.legend(fontsize=10); ax4.grid(True, alpha=0.3)
fig4.tight_layout(); fig4.savefig(os.path.join(OUT_DIR, "pred_vs_true.png"), dpi=200)

# 图5: 残差
fig5, ax5 = plt.subplots(figsize=(10, 5))
residuals = (y_pred_all - y) * 1000
for disp_val in sorted(set(y)):
    mask = y == disp_val
    ax5.scatter(np.full(mask.sum(), disp_val*1000), residuals[mask], alpha=0.5, s=25, label=f'{disp_val*1000:.0f} um')
ax5.axhline(0, color='black', linestyle='--', lw=0.8)
ax5.set_xlabel("真实位移 (um)", fontsize=12); ax5.set_ylabel("残差 (um)", fontsize=12)
ax5.set_title(f"预测残差 (Mean+-Std = {residuals.mean():.1f}+-{residuals.std():.1f} um) - v1", fontsize=14, fontweight='bold')
ax5.legend(fontsize=8, ncol=3); ax5.grid(True, alpha=0.3)
fig5.tight_layout(); fig5.savefig(os.path.join(OUT_DIR, "residuals.png"), dpi=200)

print(f"\n所有结果保存到: {OUT_DIR}")

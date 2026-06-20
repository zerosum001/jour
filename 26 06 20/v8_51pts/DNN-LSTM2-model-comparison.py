"""
多算法位移预测对比脚本
数据集: 26 06 15 (温度固定 25°C, 位移 0.00~0.20mm)
对比 6 种传统 ML + 4 种深度学习模型的位移预测效果
"""
import sys, io
# 解决 Windows GBK 编码下 Unicode 字符（如 R²）的打印问题
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import os, re, time, warnings
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# ---------- 传统机器学习 ----------
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.cross_decomposition import PLSRegression
from xgboost import XGBRegressor

# ---------- 深度学习 ----------
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# ---------- 信号处理 ----------
from scipy.signal import savgol_filter

warnings.filterwarnings('ignore')

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

# ========================== 1. 数据加载与预处理 ==========================
print("=" * 70)
print(">>> 1. 数据加载与预处理")
print("=" * 70)

data_dir = r'D:/temperture/26 06 09'
all_files = sorted(os.listdir(data_dir))
csv_files = [f for f in all_files if f.endswith('.csv')]

spectra_list = []
displacements_list = []

for filename in csv_files:
    disp_match = re.search(r'\((\d+\.?\d*)mm\)', filename)
    if not disp_match:
        print(f"警告: 无法从文件名 '{filename}' 中提取位移，跳过")
        continue
    displacement = float(disp_match.group(1))
    filepath = os.path.join(data_dir, filename)
    df_disp = pd.read_csv(filepath)
    spectrum_row = df_disp['Intensity (dBm)'].values
    spectra_list.append(spectrum_row)
    displacements_list.append(displacement)

# 重塑数据
spectral_data = np.vstack(spectra_list)
n_displacements = len(displacements_list)
n_acquisitions = 100
n_wavelengths = spectral_data.shape[1] // n_acquisitions

spectral_data = spectral_data.reshape(n_displacements, n_acquisitions, n_wavelengths)
spectral_data = spectral_data.reshape(-1, n_wavelengths)

true_displacement = np.repeat(np.array(displacements_list), n_acquisitions)

print(f"光谱特征: {spectral_data.shape}  |  位移标签: {true_displacement.shape}")
print(f"位移范围: {true_displacement.min():.3f} ~ {true_displacement.max():.3f} mm  |  波长点: {n_wavelengths}")

# 滤波去噪
filtered_spectral = savgol_filter(spectral_data, window_length=11, polyorder=2, axis=1)

# 归一化
scaler = MinMaxScaler(feature_range=(0, 1))
normalized_spectral = scaler.fit_transform(filtered_spectral)

# -------------------- 用于传统 ML 的 2D 数据 --------------------
X_2d = normalized_spectral  # (2100, 2001)
y = true_displacement

X_train_2d, X_test_2d, y_train, y_test = train_test_split(
    X_2d, y, test_size=0.2, random_state=42, shuffle=True
)

# 深度学习内部再拆分验证集 (80%训练→64%训练+16%验证)
X_train_dl, X_val_dl, y_train_dl, y_val_dl = train_test_split(
    X_train_2d, y_train, test_size=0.2, random_state=42, shuffle=True
)

# -------------------- 用于深度学习的 3D 数据 --------------------
# 转为 [N, 1, wavelengths]
X_train_dl_3d = torch.FloatTensor(X_train_dl.reshape(-1, 1, n_wavelengths))
X_val_dl_3d   = torch.FloatTensor(X_val_dl.reshape(-1, 1, n_wavelengths))
X_test_dl_3d  = torch.FloatTensor(X_test_2d.reshape(-1, 1, n_wavelengths))
y_train_dl_t   = torch.FloatTensor(y_train_dl).unsqueeze(1)
y_val_dl_t     = torch.FloatTensor(y_val_dl).unsqueeze(1)
y_test_t       = torch.FloatTensor(y_test).unsqueeze(1)

# DataLoader
train_ds = TensorDataset(X_train_dl_3d, y_train_dl_t)
val_ds   = TensorDataset(X_val_dl_3d, y_val_dl_t)
test_ds  = TensorDataset(X_test_dl_3d, y_test_t)
train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=8, shuffle=False)
test_loader  = DataLoader(test_ds, batch_size=8, shuffle=False)

print(f"训练集: {X_train_2d.shape[0]}  |  验证集: {X_val_dl.shape[0]}  |  测试集: {X_test_2d.shape[0]}")
print(f"输入维度 - ML: {X_train_2d.shape[1]}  |  DL: (1, {n_wavelengths})")

# ========================== 2. 定义评估指标 ==========================
def evaluate_model(y_true, y_pred, model_name, train_time, infer_time):
    """计算并返回 RMSE, R², MAE"""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    print(f"  {model_name:<22s} | RMSE={rmse:.6f} mm | R2={r2:.6f} | MAE={mae:.6f} mm | "
          f"训练:{train_time:.2f}s | 推理:{infer_time:.4f}s")
    return {"model": model_name, "rmse": rmse, "r2": r2, "mae": mae,
            "train_time": train_time, "infer_time": infer_time}

results = []

# ========================== 3. 传统机器学习模型 ==========================
print("\n" + "=" * 70)
print(">>> 2. 传统机器学习模型训练与评估")
print("=" * 70)

ml_models = {
    "Ridge (alpha=1.0)": Ridge(alpha=1.0),
    "PLS (n_comp=20)": PLSRegression(n_components=20),
    "SVR (RBF)": SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.01),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=20,
                                            random_state=42, n_jobs=-1),
    "XGBoost": XGBRegressor(n_estimators=200, max_depth=6, learning_rate=0.05,
                             random_state=42, n_jobs=-1, verbosity=0),
    "KNN (k=5)": KNeighborsRegressor(n_neighbors=5, n_jobs=-1),
}

for name, model in ml_models.items():
    # --- 训练 ---
    t0 = time.time()
    model.fit(X_train_2d, y_train)
    train_time = time.time() - t0

    # --- 推理 ---
    t0 = time.time()
    y_pred = model.predict(X_test_2d)
    infer_time = time.time() - t0

    results.append(evaluate_model(y_test, y_pred, name, train_time, infer_time))

# ========================== 4. 深度学习模型定义 ==========================
print("\n" + "=" * 70)
print(">>> 3. 深度学习模型训练与评估")
print("=" * 70)

class MLP(nn.Module):
    """多层感知机"""
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1)
        )
    def forward(self, x): return self.net(x)


class CNN1D(nn.Module):
    """一维卷积神经网络"""
    def __init__(self, input_length):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding='same'), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding='same'), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding='same'), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 5, padding='same'), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
    def forward(self, x):
        x = self.conv(x)
        return self.fc(x)


class LSTMModel(nn.Module):
    """纯LSTM时序模型（自适应池化处理非整除波长维度）"""
    def __init__(self, input_length):
        super().__init__()
        self.seq_len = 64
        self.feat_dim = 31  # 每个时间步的特征数
        target_len = self.seq_len * self.feat_dim  # 1984 (最接近2001)
        # 自适应池化将 2001 -> 1984，保留全局信息
        self.adaptive_pool = nn.AdaptiveAvgPool1d(target_len)
        self.lstm = nn.LSTM(input_size=self.feat_dim, hidden_size=64,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(128, 1)  # bidirectional -> 128
    def forward(self, x):
        x = x.squeeze(1)  # (B, 2001)
        x = self.adaptive_pool(x.unsqueeze(1)).squeeze(1)  # (B, 1984)
        x = x.view(x.size(0), self.seq_len, self.feat_dim)  # (B, 64, 31)
        lstm_out, _ = self.lstm(x)
        x = lstm_out[:, -1, :]  # 最后时间步
        return self.fc(x)


class CNNLSTM(nn.Module):
    """CNN-LSTM混合模型（与原始结构一致）"""
    def __init__(self, input_length):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 16, 5, padding='same'), nn.BatchNorm1d(16), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(16, 32, 5, padding='same'), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding='same'), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
        )
        self.conv_feat_dim = input_length // 8
        self.flat_dim = self.conv_feat_dim * 64
        self.time_steps = 64
        self.feat_per_step = self.flat_dim // self.time_steps
        self.lstm = nn.LSTM(input_size=self.feat_per_step, hidden_size=64,
                            batch_first=True, bidirectional=False)
        self.fc = nn.Linear(64, 1)
    def forward(self, x):
        x = self.cnn(x)
        x = x.view(x.size(0), self.time_steps, self.feat_per_step)
        lstm_out, _ = self.lstm(x)
        return self.fc(lstm_out[:, -1, :])


# ========================== 5. 深度学习训练函数 ==========================
def train_dl_model(model, model_name, epochs=100, patience=15):
    """统一训练循环，含早停机制"""
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=8, factor=0.5)

    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for inputs, labels in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()

        # 验证
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                val_loss += criterion(model(inputs), labels).item() * inputs.size(0)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    train_time = time.time() - t0
    model.load_state_dict(best_state)

    # 推理
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        y_pred = model(X_test_dl_3d).numpy().flatten()
    infer_time = time.time() - t0

    results.append(evaluate_model(y_test, y_pred, model_name, train_time, infer_time))
    return y_pred


# ---- 实例化并训练各 DL 模型 ----
dl_configs = {
    "MLP":              MLP(n_wavelengths),
    "1D-CNN":           CNN1D(n_wavelengths),
    "LSTM (BiLSTM)":    LSTMModel(n_wavelengths),
    "CNN-LSTM":         CNNLSTM(n_wavelengths),
}

dl_predictions = {}
for name, model in dl_configs.items():
    print(f"\n--- 训练 {name} ---")
    dl_predictions[name] = train_dl_model(model, name)

# ========================== 6. 综合结果汇总 ==========================
print("\n" + "=" * 70)
print(">>> 4. 综合结果汇总")
print("=" * 70)

# 按 RMSE 排序
results_sorted = sorted(results, key=lambda x: x['rmse'])

print(f"\n{'Rank':<5} {'Model':<22s} {'RMSE (mm)':<14s} {'R2':<12s} {'MAE (mm)':<14s} {'Train(s)':<10s} {'Infer(s)':<10s}")
print("-" * 95)
for i, r in enumerate(results_sorted, 1):
    print(f"{i:<5} {r['model']:<22s} {r['rmse']:<14.6f} {r['r2']:<12.6f} {r['mae']:<14.6f} {r['train_time']:<10.3f} {r['infer_time']:<10.6f}")

# ========================== 7. 可视化对比 ==========================
print("\n" + "=" * 70)
print(">>> 5. 生成可视化对比图表")
print("=" * 70)

def set_chinese_font():
    chinese_fonts = ['Microsoft YaHei', 'SimHei', 'WenQuanYi Zen Hei', 'Arial Unicode MS']
    for font_name in chinese_fonts:
        try:
            fm.findfont(fm.FontProperties(family=font_name))
            plt.rcParams['font.sans-serif'] = [font_name, 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            print(f"使用中文字体：{font_name}")
            break
        except:
            continue

set_chinese_font()

model_names = [r['model'] for r in results_sorted]
rmse_vals  = [r['rmse'] for r in results_sorted]
r2_vals    = [r['r2'] for r in results_sorted]
mae_vals   = [r['mae'] for r in results_sorted]
colors     = ['#E74C3C' if 'CNN' in n or 'LSTM' in n or 'MLP' in n else '#3498DB' for n in model_names]

fig = plt.figure(figsize=(20, 10))

# ------ 左上: RMSE 对比条形图 ------
ax1 = fig.add_subplot(2, 3, 1)
bars = ax1.barh(model_names, rmse_vals, color=colors, edgecolor='white')
ax1.set_xlabel('RMSE (mm)', fontsize=11)
ax1.set_title('模型 RMSE 对比（越小越好）', fontsize=13, fontweight='bold')
ax1.invert_yaxis()
for bar, v in zip(bars, rmse_vals):
    ax1.text(bar.get_width() + max(rmse_vals)*0.005, bar.get_y() + bar.get_height()/2,
             f'{v:.5f}', va='center', fontsize=9)

# ------ 中上: R² 对比条形图 ------
ax2 = fig.add_subplot(2, 3, 2)
bars = ax2.barh(model_names, r2_vals, color=colors, edgecolor='white')
ax2.set_xlabel('R2 Score', fontsize=11)
ax2.set_title('模型 R2 对比（越接近1越好）', fontsize=13, fontweight='bold')
ax2.invert_yaxis()
for bar, v in zip(bars, r2_vals):
    ax2.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
             f'{v:.4f}', va='center', fontsize=9)

# ------ 右上: MAE 对比条形图 ------
ax3 = fig.add_subplot(2, 3, 3)
bars = ax3.barh(model_names, mae_vals, color=colors, edgecolor='white')
ax3.set_xlabel('MAE (mm)', fontsize=11)
ax3.set_title('模型 MAE 对比（越小越好）', fontsize=13, fontweight='bold')
ax3.invert_yaxis()
for bar, v in zip(bars, mae_vals):
    ax3.text(bar.get_width() + max(mae_vals)*0.005, bar.get_y() + bar.get_height()/2,
             f'{v:.5f}', va='center', fontsize=9)

# ------ 下方: 最优模型散点图 ------
best_model = results_sorted[0]
best_name = best_model['model']

# 获取最优模型预测值
if best_name in dl_predictions:
    best_pred = dl_predictions[best_name]
else:
    # ML 模型重新预测
    for name, model in ml_models.items():
        if name == best_name:
            best_pred = model.predict(X_test_2d)
            break

# 左下: 真实 vs 预测散点
ax4 = fig.add_subplot(2, 3, 4)
ax4.scatter(y_test, best_pred, color='#2E86AB', alpha=0.6, edgecolors='white', s=40)
ax4.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
ax4.set_xlabel('真实位移 (mm)', fontsize=11)
ax4.set_ylabel('预测位移 (mm)', fontsize=11)
ax4.set_title(f'最优模型 [{best_name}]\n真实 vs 预测位移', fontsize=12, fontweight='bold')
ax4.grid(alpha=0.2)

# 中下: 残差图
ax5 = fig.add_subplot(2, 3, 5)
residuals = y_test - best_pred
ax5.scatter(y_test, residuals, color='#A23B72', alpha=0.6, edgecolors='white', s=40)
ax5.axhline(y=0, color='black', linestyle='--', lw=2)
ax5.set_xlabel('真实位移 (mm)', fontsize=11)
ax5.set_ylabel('残差 (mm)', fontsize=11)
ax5.set_title(f'最优模型 [{best_name}]\n预测残差分布', fontsize=12, fontweight='bold')
ax5.grid(alpha=0.2)
# 标注 ±3σ 范围
std_res = np.std(residuals)
ax5.axhline(y=+3*std_res, color='red', linestyle=':', alpha=0.5, label=f'+3σ={3*std_res:.5f}')
ax5.axhline(y=-3*std_res, color='red', linestyle=':', alpha=0.5, label=f'-3σ={-3*std_res:.5f}')
ax5.legend(fontsize=8)

# 右下: 训练时间对比
ax6 = fig.add_subplot(2, 3, 6)
train_times = [r['train_time'] for r in results_sorted]
bars = ax6.barh(model_names, train_times, color=colors, edgecolor='white')
ax6.set_xlabel('训练时间 (s)', fontsize=11)
ax6.set_title('模型训练时间对比', fontsize=13, fontweight='bold')
ax6.invert_yaxis()
for bar, v in zip(bars, train_times):
    ax6.text(bar.get_width() + max(train_times)*0.01, bar.get_y() + bar.get_height()/2,
             f'{v:.2f}s', va='center', fontsize=9)

plt.suptitle('位移预测：传统 ML vs 深度学习 全面对比', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('Displacement_Model_Comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n图表已保存为 Displacement_Model_Comparison.png")
print("\n全部完成！")

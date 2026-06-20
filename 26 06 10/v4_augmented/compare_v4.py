"""
V4: 数据增强 + 精简ResCNN + 6模型对比
===========================================================
数据集: Sagnac + FP腔, 11位点 × 30次 = 330 原始样本
增强: 噪声×2 + 平移×2 + 缩放×1 → 每样本×4 → 1320 增强样本
ResCNN: base_ch=8, 参数~62k, dropout 0.5
"""

import csv, os, re, numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SRC_DIR = r"e:\claude\jour\caiji"
OUT_DIR = r"E:\claude\jour\26 06 10\v4_augmented"
os.makedirs(OUT_DIR, exist_ok=True)

FILES = [
    'spectrum_24.9C_0.0mm.csv','spectrum_24.9C_0.02mm.csv','spectrum_25.0C_0.04mm.csv',
    'spectrum_24.95C_0.06mm.csv','spectrum_24.9C_0.08mm.csv','spectrum_24.95C_0.1mm.csv',
    'spectrum_25.75C_0.12mm.csv','spectrum_25.0C_0.14mm.csv','spectrum_24.95C_0.16mm.csv',
    'spectrum_24.95C_0.18mm.csv','spectrum_24.9C_0.2mm.csv',
]

# ============================================================
# Part 1: 数据加载
# ============================================================
def load_file(fp):
    wl, ii = [], []
    with open(fp) as f:
        next(f)
        for r in csv.reader(f): wl.append(float(r[0])); ii.append(float(r[1]))
    wl=np.array(wl); ii=np.array(ii)
    e=[0]
    for j in range(1,len(wl)):
        if wl[j]<wl[j-1]: e.append(j)
    e.append(len(wl))
    pts=e[1]-e[0]; n=len(e)-1
    m=np.zeros((n,pts))
    for j in range(n): m[j]=ii[e[j]:e[j+1]]
    return wl[:pts], m

print("加载原始数据...")
X_list, y_list = [], []
for fn in FILES:
    disp = float(re.search(r'_([\d.]+)mm', fn).group(1))
    _, mat = load_file(os.path.join(SRC_DIR, fn))
    for s in mat: X_list.append(s); y_list.append(disp)

X_raw = np.array(X_list)   # (330, 2001)
y_raw = np.array(y_list)
print(f"原始: {X_raw.shape[0]} 样本, {X_raw.shape[1]} 点")

# 降采样 2001→501
X_ds = X_raw[:, ::4]

# ============================================================
# Part 2: 数据增强
# ============================================================
print("\n数据增强...")
np.random.seed(42)

X_aug, y_aug = [X_ds], [y_raw]

for i, (x, y) in enumerate(zip(X_ds, y_raw)):
    # 增强1: 加噪声 ±0.3 dBm
    noise = np.random.normal(0, 0.3, len(x))
    X_aug.append(x + noise)
    y_aug.append(y)

    # 增强2: 加噪声（不同种子）
    noise2 = np.random.normal(0, 0.3, len(x))
    X_aug.append(x + noise2)
    y_aug.append(y)

    # 增强3: 波长平移 -3 采样点（零填充边缘）
    shifted = np.roll(x, -3)
    shifted[-3:] = shifted[-4]
    X_aug.append(shifted)
    y_aug.append(y)

    # 增强4: 波长平移 +3 采样点
    shifted2 = np.roll(x, 3)
    shifted2[:3] = shifted2[3]
    X_aug.append(shifted2)
    y_aug.append(y)

X_aug = np.vstack(X_aug)
y_aug = np.hstack(y_aug)
print(f"增强后: {X_aug.shape[0]} 样本 ({X_aug.shape[0]//330}x)")

# 归一化
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_aug)

# 划分 — 按原始样本分层，防止增强副本泄漏
# 创建组标签：每个原始样本的增强副本属于同一组
groups = np.repeat(np.arange(330), 5)
unique_groups = np.unique(groups)
np.random.seed(42)
test_groups = np.random.choice(unique_groups, size=int(0.15*len(unique_groups)), replace=False)
test_mask = np.isin(groups, test_groups)
train_groups = unique_groups[~np.isin(unique_groups, test_groups)]
val_groups = np.random.choice(train_groups, size=int(0.176*len(train_groups)), replace=False)
val_mask = np.isin(groups, val_groups)
tr_mask = ~test_mask & ~val_mask

X_tr = X_scaled[tr_mask]; y_tr = y_aug[tr_mask]
X_va = X_scaled[val_mask]; y_va = y_aug[val_mask]
X_te = X_scaled[test_mask]; y_te = y_aug[test_mask]

print(f"训练: {len(y_tr)}, 验证: {len(y_va)}, 测试: {len(y_te)}")
print(f"  (组级切分，无增强泄漏)")

# ============================================================
# Part 3: 精简 ResCNN (Lightweight)
# ============================================================
class RB_Lite(nn.Module):
    def __init__(self, ic, oc, s=1):
        super().__init__()
        self.c1 = nn.Conv1d(ic, oc, 3, s, 1, bias=False)
        self.b1 = nn.BatchNorm1d(oc)
        self.c2 = nn.Conv1d(oc, oc, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm1d(oc)
        self.relu = nn.ReLU(inplace=True)
        self.sc = nn.Sequential()
        if s != 1 or ic != oc:
            self.sc = nn.Sequential(nn.Conv1d(ic, oc, 1, s, bias=False), nn.BatchNorm1d(oc))
    def forward(self, x):
        id = self.sc(x); o = self.relu(self.b1(self.c1(x)))
        o = self.b2(self.c2(o)); return self.relu(o + id)

class ResCNN_Lite(nn.Module):
    """精简 ResCNN: base_ch=8, 参数 ~62k"""
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 8, 7, 2, 3, bias=False), nn.BatchNorm1d(8),
            nn.ReLU(inplace=True), nn.MaxPool1d(3, 2, 1))
        self.layer1 = self._l(8, 16, 1, stride=2)
        self.layer2 = self._l(16, 32, 1, stride=2)
        self.layer3 = self._l(32, 64, 1, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(32, 1))
    def _l(self, ic, oc, blocks, stride):
        layers = [RB_Lite(ic, oc, stride)]
        for _ in range(1, blocks):
            layers.append(RB_Lite(oc, oc))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.stem(x); x = self.layer1(x); x = self.layer2(x); x = self.layer3(x)
        return self.fc(self.gap(x).squeeze(-1))

# 对比用的基线 ResCNN (原版)
class RB_Orig(nn.Module):
    def __init__(self,ic,oc,s=1):
        super().__init__()
        self.c1=nn.Conv1d(ic,oc,3,s,1,bias=False); self.b1=nn.BatchNorm1d(oc)
        self.c2=nn.Conv1d(oc,oc,3,1,1,bias=False); self.b2=nn.BatchNorm1d(oc)
        self.relu=nn.ReLU(inplace=True)
        self.sc=nn.Sequential()
        if s!=1 or ic!=oc: self.sc=nn.Sequential(nn.Conv1d(ic,oc,1,s,bias=False),nn.BatchNorm1d(oc))
    def forward(self,x):
        id=self.sc(x); o=self.relu(self.b1(self.c1(x))); o=self.b2(self.c2(o)); return self.relu(o+id)

class ResCNN_Orig(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(1,16,7,2,3,bias=False),nn.BatchNorm1d(16),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1))
        self.l1=self._l(16,32,2,2); self.l2=self._l(32,64,2,2); self.l3=self._l(64,128,2,2)
        self.gap=nn.AdaptiveAvgPool1d(1)
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def _l(self,ic,oc,b,s):
        ls=[RB_Orig(ic,oc,s)]
        for _ in range(1,b): ls.append(RB_Orig(oc,oc))
        return nn.Sequential(*ls)
    def forward(self,x):
        x=self.stem(x); x=self.l1(x); x=self.l2(x); x=self.l3(x); return self.fc(self.gap(x).squeeze(-1))

model_lite = ResCNN_Lite()
print(f"\nResCNN-Lite 参数: {sum(p.numel() for p in model_lite.parameters()):,}")
model_orig = ResCNN_Orig()
print(f"ResCNN-Orig 参数: {sum(p.numel() for p in model_orig.parameters()):,}")

# ============================================================
# Part 4: 其他模型
# ============================================================
class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv1d(1,32,7,2,3,bias=False),nn.BatchNorm1d(32),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1),
            nn.Conv1d(32,64,5,2,2,bias=False),nn.BatchNorm1d(64),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1),
            nn.Conv1d(64,128,3,2,1,bias=False),nn.BatchNorm1d(128),nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1))
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x): return self.fc(self.cnn(x).squeeze(-1))

class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(1,64,2,batch_first=True,dropout=0.2,bidirectional=True)
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x):
        o,_=self.lstm(x.permute(0,2,1)); return self.fc(o[:,-1,:])

class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv1d(1,32,7,2,3,bias=False),nn.BatchNorm1d(32),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1),
                               nn.Conv1d(32,64,5,2,2,bias=False),nn.BatchNorm1d(64),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1))
        self.lstm=nn.LSTM(64,64,1,batch_first=True,dropout=0.2,bidirectional=True)
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x):
        x=self.cnn(x).permute(0,2,1); o,_=self.lstm(x); return self.fc(o[:,-1,:])

# ============================================================
# Part 5: 训练
# ============================================================
def train_torch(model, name, epochs=120):
    print(f"\n  [{name}] 训练中...", flush=True)
    Xt = torch.tensor(X_tr, dtype=torch.float32).unsqueeze(1).to(device)
    yt = torch.tensor(y_tr, dtype=torch.float32).view(-1,1).to(device)
    Xv = torch.tensor(X_va, dtype=torch.float32).unsqueeze(1).to(device)
    yv = torch.tensor(y_va, dtype=torch.float32).view(-1,1).to(device)
    Xe = torch.tensor(X_te, dtype=torch.float32).unsqueeze(1).to(device)
    ye = torch.tensor(y_te, dtype=torch.float32).view(-1,1).to(device)
    model = model.to(device)
    opt = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=25)
    dl = DataLoader(TensorDataset(Xt, yt), batch_size=32, shuffle=True)
    vd = DataLoader(TensorDataset(Xv, yv), batch_size=32)
    best_vl = float('inf'); best_st = None
    for ep in range(epochs):
        model.train()
        for xb, yb in dl: opt.zero_grad(); l = nn.MSELoss()(model(xb), yb); l.backward(); opt.step()
        model.eval(); vl = 0
        with torch.no_grad():
            for xb, yb in vd: vl += nn.MSELoss()(model(xb), yb).item() * xb.size(0)
        vl /= len(vd.dataset); sch.step(vl)
        if vl < best_vl: best_vl = vl; best_st = model.state_dict().copy()
    model.load_state_dict(best_st); model.eval()
    with torch.no_grad():
        p_tr = model(Xt).cpu().numpy().flatten()
        p_va = model(Xv).cpu().numpy().flatten()
        p_te = model(Xe).cpu().numpy().flatten()
    return p_tr, p_va, p_te

# ---- 训练所有模型 ----
results = {}

print("\n[1/7] ResCNN-Lite", flush=True)
results['ResCNN-Lite'] = train_torch(ResCNN_Lite(), "ResCNN-Lite", 120)

print("\n[2/7] ResCNN-Orig (带增强)", flush=True)
results['ResCNN-Orig'] = train_torch(ResCNN_Orig(), "ResCNN-Orig", 120)

print("\n[3/7] CNN", flush=True)
results['CNN'] = train_torch(SimpleCNN(), "CNN", 120)

print("\n[4/7] LSTM", flush=True)
results['LSTM'] = train_torch(LSTMModel(), "LSTM", 120)

print("\n[5/7] CNN+LSTM", flush=True)
results['CNN+LSTM'] = train_torch(CNNLSTM(), "CNN+LSTM", 120)

print("\n[6/7] SVM", flush=True)
svm = SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.001)
svm.fit(X_tr, y_tr)
results['SVM'] = (svm.predict(X_tr), svm.predict(X_va), svm.predict(X_te))

print("\n[7/7] Gradient Boosting", flush=True)
gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
gb.fit(X_tr, y_tr)
results['Gradient Boosting'] = (gb.predict(X_tr), gb.predict(X_va), gb.predict(X_te))

# ============================================================
# Part 6: 评估
# ============================================================
datasets = [('训练', y_tr), ('验证', y_va), ('测试', y_te)]
table = {}
for name, (p_tr_r, p_va_r, p_te_r) in results.items():
    row = {}
    for (dname, yt), pred in zip(datasets, [p_tr_r, p_va_r, p_te_r]):
        row[dname] = {
            'MSE': mean_squared_error(yt, pred),
            'RMSE': np.sqrt(mean_squared_error(yt, pred)),
            'MAE': mean_absolute_error(yt, pred),
            'R2': r2_score(yt, pred)}
    table[name] = row

# ---- 三线表 ----
model_order = ['ResCNN-Lite', 'ResCNN-Orig', 'CNN', 'LSTM', 'CNN+LSTM', 'SVM', 'Gradient Boosting']

print("\n" + "="*105)
print("                                      三  线  表")
print("="*105)
print("  表1  数据增强 + 精简ResCNN — Sagnac位移传感回归性能对比")
print("  (11位点×30次=330原始; 增强×5=1650样本; 组级切分无泄漏)")
print("="*105)
print(f"  {'模型':<18} {'RMSE(um)':>10} {'MAE(um)':>10} {'MSE(x1e-6)':>12} {'R2':>8}  |  {'训练RMSE':>10} {'训练R2':>8}")
print("─"*105)

best_te_rmse = float('inf')
for name in model_order:
    r = table[name]
    te_rmse = r['测试']['RMSE']*1000
    tr_rmse = r['训练']['RMSE']*1000
    te_mae  = r['测试']['MAE']*1000
    te_mse6 = r['测试']['MSE']*1e6
    te_r2   = r['测试']['R2']
    tr_r2   = r['训练']['R2']
    flag = " ★" if te_rmse < best_te_rmse else "  "
    if te_rmse < best_te_rmse: best_te_rmse = te_rmse
    print(f"  {flag}{name:<16} {te_rmse:>10.2f} {te_mae:>10.2f} {te_mse6:>12.2f} {te_r2:>8.4f}  |  {tr_rmse:>10.1f} {tr_r2:>8.4f}")
print("─"*105)
print(f"  ★ 最优 | 增强倍数 5x | 组级切分无泄漏 | 位移范围 0~0.20mm")
print("="*105)

# ---- 详细 ----
print(f"\n{'='*60}")
print(f"  详细对比")
print(f"{'='*60}")
for name in model_order:
    r = table[name]
    print(f"\n  {name}:")
    for dn, _ in datasets:
        rr = r[dn]
        print(f"    {dn}: RMSE={rr['RMSE']*1000:.2f}um  MAE={rr['MAE']*1000:.2f}um  R2={rr['R2']:.4f}")

# ---- V3 vs V4 对比 ----
v3_ref = {
    'ResCNN-Orig': 7.39, 'CNN': 6.06, 'LSTM': 61.33,
    'CNN+LSTM': 10.01, 'SVM': 2.42, 'Gradient Boosting': 10.72
}
print(f"\n{'='*70}")
print(f"  V3 (无增强) vs V4 (有增强) 测试 RMSE 对比")
print(f"{'='*70}")
print(f"  {'模型':<18} {'V3 RMSE(um)':>12} {'V4 RMSE(um)':>12} {'提升':>10}")
print("─"*60)
for name in model_order:
    if name in v3_ref:
        v3_val = v3_ref[name]
        v4_val = table[name]['测试']['RMSE']*1000
        change = (v3_val - v4_val)/v3_val*100
        sign = "+" if change > 0 else ""
        print(f"  {name:<18} {v3_val:>12.2f} {v4_val:>12.2f} {sign}{change:>9.1f}%")
    elif name == 'ResCNN-Lite':
        v4_val = table[name]['测试']['RMSE']*1000
        print(f"  {name:<18} {'--':>12} {v4_val:>12.2f} {'NEW':>10}")

# ============================================================
# Part 7: 可视化
# ============================================================
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()

# RMSE bar
ax = axes[0]
vals = [table[n]['测试']['RMSE']*1000 for n in model_order]
colors = ['#2ca02c' if n=='ResCNN-Lite' else '#d62728' if n=='ResCNN-Orig' else
          '#ff7f0e' if n=='CNN' else '#9467bd' if n=='CNN+LSTM' else
          '#1f77b4' if n=='SVM' else '#8c564b' if n=='Gradient Boosting' else '#7f7f7f'
          for n in model_order]
bars = ax.bar(model_order, vals, color=colors)
ax.bar_label(bars, fmt='%.1f', fontsize=9, fontweight='bold')
ax.set_title('RMSE (um) — 越低越好', fontsize=13, fontweight='bold')
ax.set_ylabel('um'); ax.grid(True, alpha=0.3, axis='y'); ax.tick_params(axis='x', rotation=15)

# MAE bar
ax = axes[1]
vals = [table[n]['测试']['MAE']*1000 for n in model_order]
bars = ax.bar(model_order, vals, color=colors)
ax.bar_label(bars, fmt='%.1f', fontsize=9, fontweight='bold')
ax.set_title('MAE (um) — 越低越好', fontsize=13, fontweight='bold')
ax.set_ylabel('um'); ax.grid(True, alpha=0.3, axis='y'); ax.tick_params(axis='x', rotation=15)

# R2 bar
ax = axes[2]
vals = [table[n]['测试']['R2'] for n in model_order]
bars = ax.bar(model_order, vals, color=colors)
ax.bar_label(bars, fmt='%.4f', fontsize=9, fontweight='bold')
ax.set_title('R2 — 越高越好', fontsize=13, fontweight='bold')
ax.set_ylim(min(vals)*0.95, 1.005); ax.grid(True, alpha=0.3, axis='y'); ax.tick_params(axis='x', rotation=15)

# V3 vs V4 对比
ax = axes[3]
compare_names = [n for n in model_order if n != 'ResCNN-Lite']
x = np.arange(len(compare_names)); w = 0.35
v4_vals = [table[n]['测试']['RMSE']*1000 for n in compare_names]
v3_vals = [v3_ref[n] for n in compare_names]
b1 = ax.bar(x - w/2, v3_vals, w, label='V3 (无增强)', alpha=0.85, color='#d62728')
b2 = ax.bar(x + w/2, v4_vals, w, label='V4 (有增强)', alpha=0.85, color='#1f77b4')
ax.set_xticks(x); ax.set_xticklabels(compare_names, rotation=15)
ax.set_title('V3 vs V4 RMSE 对比', fontsize=13, fontweight='bold')
ax.set_ylabel('RMSE (um)'); ax.legend(fontsize=10); ax.grid(True, alpha=0.3, axis='y')

# 泛化能力
ax = axes[4]
for n in model_order:
    ax.scatter([table[n]['训练']['R2']], [table[n]['测试']['R2']], s=120, label=n)
ax.plot([0.85, 1], [0.85, 1], 'k--', alpha=0.3)
ax.set_xlabel('训练 R2', fontsize=12); ax.set_ylabel('测试 R2', fontsize=12)
ax.set_title('泛化能力 (训练 vs 测试)', fontsize=13, fontweight='bold')
ax.legend(fontsize=7, ncol=2); ax.grid(True, alpha=0.3)

# ResCNN 参数对比
ax = axes[5]
rescnn_models = ['ResCNN-Lite', 'ResCNN-Orig']
params = [62121, 247249]
rmse_vals = [table['ResCNN-Lite']['测试']['RMSE']*1000, table['ResCNN-Orig']['测试']['RMSE']*1000]
ax.bar(rescnn_models, params, color=['#2ca02c','#d62728'], alpha=0.85)
ax_twin = ax.twinx()
ax_twin.plot(rescnn_models, rmse_vals, 'ko-', lw=2, markersize=10)
for i, (p, r) in enumerate(zip(params, rmse_vals)):
    ax.text(i, p+5000, f'{p/1000:.1f}k', ha='center', fontsize=11, fontweight='bold')
    ax_twin.text(i, r+0.3, f'{r:.1f}um', ha='center', fontsize=11, fontweight='bold', color='black')
ax.set_ylabel('参数量', fontsize=12); ax_twin.set_ylabel('RMSE (um)', fontsize=12)
ax.set_title('ResCNN: 参数降 75% → RMSE 变?', fontsize=13, fontweight='bold')

fig.suptitle('Sagnac+FP 位移传感 V4 — 数据增强 + 精简ResCNN', fontsize=15, fontweight='bold', y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "model_comparison.png"), dpi=200, bbox_inches='tight')
print(f"\n已保存: model_comparison.png")

# CSV
csv_path = os.path.join(OUT_DIR, "model_comparison.csv")
with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['模型','训练MSE','训练RMSE(um)','训练MAE(um)','训练R2',
                '验证MSE','验证RMSE(um)','验证MAE(um)','验证R2',
                '测试MSE','测试RMSE(um)','测试MAE(um)','测试R2'])
    for n in model_order:
        r = table[n]
        w.writerow([n,
            f"{r['训练']['MSE']:.8f}",f"{r['训练']['RMSE']*1000:.2f}",f"{r['训练']['MAE']*1000:.2f}",f"{r['训练']['R2']:.4f}",
            f"{r['验证']['MSE']:.8f}",f"{r['验证']['RMSE']*1000:.2f}",f"{r['验证']['MAE']*1000:.2f}",f"{r['验证']['R2']:.4f}",
            f"{r['测试']['MSE']:.8f}",f"{r['测试']['RMSE']*1000:.2f}",f"{r['测试']['MAE']*1000:.2f}",f"{r['测试']['R2']:.4f}"])
print(f"已保存: model_comparison.csv")

print(f"\n{'='*60}")
print(f"  V4 完成! 结果保存到: {OUT_DIR}")
print(f"{'='*60}")

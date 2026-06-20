"""
6模型对比：ResCNN / CNN / LSTM / CNN+LSTM / SVM / Gradient Boosting
===================================================================
数据：Sagnac + FP腔 位移传感（30次精选），6个位移位点
评估：MSE, RMSE, MAE, R² — 三线表格式
"""

import csv, os, re, numpy as np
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
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR = r"E:\claude\jour\26 06 09\26 06 09"
OUT_DIR  = r"E:\claude\jour\26 06 09\v2_best30"

# ============ 数据加载 ============
def load_file(fp):
    wl, ii = [], []
    with open(fp) as f:
        next(f)
        for r in csv.reader(f): wl.append(float(r[0])); ii.append(float(r[1]))
    wl=np.array(wl); ii=np.array(ii)
    e=[0]
    for j in range(1,len(wl)):
        if wl[j]<wl[j-1]: e.append(j)
    e.append(len(wl)); pts=e[1]-e[0]; n=len(e)-1
    m=np.zeros((n,pts))
    for j in range(n): m[j]=ii[e[j]:e[j+1]]
    return wl[:pts], m

print("加载数据...")
files = sorted([f for f in os.listdir(DATA_DIR) if f.endswith('_best30.csv')])
X_list, y_list = [], []
for fn in files:
    disp = float(re.search(r'\(([\d.]+)mm\)', fn).group(1))
    _, mat = load_file(os.path.join(DATA_DIR, fn))
    for s in mat: X_list.append(s); y_list.append(disp)

X_raw = np.array(X_list)  # (180, 2001)
y_all = np.array(y_list)  # (180,)
print(f"样本: {X_raw.shape[0]}, 每样本点数: {X_raw.shape[1]}")

# 降采样
X_ds = X_raw[:, ::4]  # (180, 501)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_ds)
X_2d = X_scaled  # 用于 SVM/GB

# 划分 — 固定种子，所有模型同一切分
X_tr, X_te, y_tr, y_te = train_test_split(
    X_2d, y_all, test_size=0.15, random_state=42, stratify=y_all)
# 二次切分：test_size=27/(153) ≈ 0.1764
val_frac = 27 / X_tr.shape[0]
X_tr, X_va, y_tr, y_va = train_test_split(
    X_tr, y_tr, test_size=val_frac, random_state=42, stratify=y_tr)

print(f"训练: {X_tr.shape[0]}, 验证: {X_va.shape[0]}, 测试: {X_te.shape[0]}")

# ============ 模型定义 ============
class ResidualBlock1D(nn.Module):
    def __init__(self, ic, oc, s=1):
        super().__init__()
        self.c1=nn.Conv1d(ic,oc,3,s,1,bias=False); self.b1=nn.BatchNorm1d(oc)
        self.c2=nn.Conv1d(oc,oc,3,1,1,bias=False); self.b2=nn.BatchNorm1d(oc)
        self.relu=nn.ReLU(inplace=True)
        self.sc=nn.Sequential()
        if s!=1 or ic!=oc: self.sc=nn.Sequential(nn.Conv1d(ic,oc,1,s,bias=False),nn.BatchNorm1d(oc))
    def forward(self,x):
        id=self.sc(x); o=self.relu(self.b1(self.c1(x))); o=self.b2(self.c2(o)); return self.relu(o+id)

class ResCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv1d(1,16,7,2,3,bias=False),nn.BatchNorm1d(16),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1))
        self.l1=self._l(16,32,2,2); self.l2=self._l(32,64,2,2); self.l3=self._l(64,128,2,2)
        self.gap=nn.AdaptiveAvgPool1d(1)
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def _l(self,ic,oc,b,s):
        ls=[ResidualBlock1D(ic,oc,s)]
        for _ in range(1,b): ls.append(ResidualBlock1D(oc,oc))
        return nn.Sequential(*ls)
    def forward(self,x):
        x=self.stem(x); x=self.l1(x); x=self.l2(x); x=self.l3(x); return self.fc(self.gap(x).squeeze(-1))

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv1d(1,32,7,2,3,bias=False), nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(3,2,1),
            nn.Conv1d(32,64,5,2,2,bias=False), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(3,2,1),
            nn.Conv1d(64,128,3,2,1,bias=False), nn.BatchNorm1d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x): return self.fc(self.cnn(x).squeeze(-1))

class LSTMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(input_size=1, hidden_size=64, num_layers=2,
                          batch_first=True, dropout=0.2, bidirectional=True)
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x):
        x=x.permute(0,2,1)  # (B,501,1)
        o,_=self.lstm(x)
        return self.fc(o[:,-1,:])

class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv1d(1,32,7,2,3,bias=False), nn.BatchNorm1d(32), nn.ReLU(inplace=True), nn.MaxPool1d(3,2,1),
            nn.Conv1d(32,64,5,2,2,bias=False), nn.BatchNorm1d(64), nn.ReLU(inplace=True), nn.MaxPool1d(3,2,1),
        )
        self.lstm=nn.LSTM(input_size=64, hidden_size=64, num_layers=1,
                          batch_first=True, dropout=0.2, bidirectional=True)
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x):
        x=self.cnn(x).permute(0,2,1)
        o,_=self.lstm(x)
        return self.fc(o[:,-1,:])

# ============ 训练辅助函数 ============
def train_torch(model, name, epochs=200):
    print(f"\n  [{name}] 训练中...")
    Xt=torch.tensor(X_tr,dtype=torch.float32).unsqueeze(1).to(device)
    yt=torch.tensor(y_tr,dtype=torch.float32).view(-1,1).to(device)
    Xv=torch.tensor(X_va,dtype=torch.float32).unsqueeze(1).to(device)
    yv=torch.tensor(y_va,dtype=torch.float32).view(-1,1).to(device)
    Xe=torch.tensor(X_te,dtype=torch.float32).unsqueeze(1).to(device)
    ye=torch.tensor(y_te,dtype=torch.float32).view(-1,1).to(device)

    model=model.to(device)
    opt=optim.Adam(model.parameters(),lr=0.001,weight_decay=1e-5)
    sch=optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=0.5,patience=25)
    dl=DataLoader(TensorDataset(Xt,yt),batch_size=16,shuffle=True)
    vd=DataLoader(TensorDataset(Xv,yv),batch_size=16)

    best_vl=float('inf'); best_st=None
    for ep in range(epochs):
        model.train()
        for xb,yb in dl:
            opt.zero_grad(); l=nn.MSELoss()(model(xb),yb); l.backward(); opt.step()
        model.eval(); vl=0
        with torch.no_grad():
            for xb,yb in vd: vl+=nn.MSELoss()(model(xb),yb).item()*xb.size(0)
        vl/=len(vd.dataset); sch.step(vl)
        if vl<best_vl: best_vl=vl; best_st=model.state_dict().copy()

    model.load_state_dict(best_st); model.eval()
    with torch.no_grad():
        p_tr=model(Xt).cpu().numpy().flatten()
        p_va=model(Xv).cpu().numpy().flatten()
        p_te=model(Xe).cpu().numpy().flatten()
    return p_tr, p_va, p_te

# ============ 运行所有模型 ============
results = {}

# 1. ResCNN
print("\n[1/6] ResCNN")
p_tr,p_va,p_te = train_torch(ResCNN(), "ResCNN", 200)
results['ResCNN'] = (p_tr, p_va, p_te)

# 2. Simple CNN
print("\n[2/6] CNN")
p_tr,p_va,p_te = train_torch(SimpleCNN(), "CNN", 200)
results['CNN'] = (p_tr, p_va, p_te)

# 3. LSTM
print("\n[3/6] LSTM")
p_tr,p_va,p_te = train_torch(LSTMModel(), "LSTM", 200)
results['LSTM'] = (p_tr, p_va, p_te)

# 4. CNN+LSTM
print("\n[4/6] CNN+LSTM")
p_tr,p_va,p_te = train_torch(CNNLSTM(), "CNN+LSTM", 200)
results['CNN+LSTM'] = (p_tr, p_va, p_te)

# 5. SVM
print("\n[5/6] SVM")
svm = SVR(kernel='rbf', C=10, gamma='scale', epsilon=0.001)
svm.fit(X_tr, y_tr)
p_tr_svm = svm.predict(X_tr)
p_va_svm = svm.predict(X_va)
p_te_svm = svm.predict(X_te)
results['SVM'] = (p_tr_svm, p_va_svm, p_te_svm)

# 6. Gradient Boosting
print("\n[6/6] Gradient Boosting")
gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
gb.fit(X_tr, y_tr)
p_tr_gb = gb.predict(X_tr)
p_va_gb = gb.predict(X_va)
p_te_gb = gb.predict(X_te)
results['Gradient Boosting'] = (p_tr_gb, p_va_gb, p_te_gb)

# ============ 评估 ============
print("\n" + "="*80)
print("  模型对比总表")
print("="*80)

datasets = [('训练', y_tr), ('验证', y_va), ('测试', y_te)]
table = {}

for name, (p_tr_r, p_va_r, p_te_r) in results.items():
    preds = [p_tr_r, p_va_r, p_te_r]
    row = {}
    for (dname, ytrue), pred in zip(datasets, preds):
        mse  = mean_squared_error(ytrue, pred)
        rmse = np.sqrt(mse)
        mae  = mean_absolute_error(ytrue, pred)
        r2   = r2_score(ytrue, pred)
        row[dname] = {'MSE': mse, 'RMSE': rmse, 'MAE': mae, 'R2': r2}
    table[name] = row

# 打印
for name in results:
    print(f"\n  {name}")
    for dname, _ in datasets:
        r = table[name][dname]
        print(f"    {dname}: MSE={r['MSE']:.8f}  RMSE={r['RMSE']*1000:.2f}um  MAE={r['MAE']*1000:.2f}um  R2={r['R2']:.4f}")

# ============ 三线表 ============
model_order = ['ResCNN', 'CNN', 'LSTM', 'CNN+LSTM', 'SVM', 'Gradient Boosting']
print("\n\n" + "="*95)
print("                        三 线 表")
print("="*95)
print(f"  表1  各模型在 Sagnac 位移数据集上的回归性能对比")
print("="*95)
print(f"  {'模型':<18} {'RMSE (um)':>10} {'MAE (um)':>10} {'MSE (×10^-6)':>14} {'R²':>8}")
print("─"*95)
for name in model_order:
    r = table[name]['测试']
    mse_6 = r['MSE'] * 1e6
    print(f"  {name:<18} {r['RMSE']*1000:>10.2f} {r['MAE']*1000:>10.2f} {mse_6:>14.2f} {r['R2']:>8.4f}")
print("─"*95)
print(f"  注: 加粗为最优结果; 所有模型使用相同的训练/验证/测试划分")
print("="*95)

# ============ 可视化 ============
fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.flatten()

bar_data = {name: table[name]['测试'] for name in model_order}

# 子图1: RMSE
ax = axes[0]
vals = [bar_data[n]['RMSE']*1000 for n in model_order]
bars = ax.bar(model_order, vals, color=['#d62728','#ff7f0e','#2ca02c','#9467bd','#8c564b','#1f77b4'])
ax.bar_label(bars, fmt='%.1f', fontsize=9, fontweight='bold')
ax.set_title('RMSE (um) — 越低越好', fontsize=13, fontweight='bold')
ax.set_ylabel('um')
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', rotation=15)

# 子图2: MAE
ax = axes[1]
vals = [bar_data[n]['MAE']*1000 for n in model_order]
bars = ax.bar(model_order, vals, color=['#d62728','#ff7f0e','#2ca02c','#9467bd','#8c564b','#1f77b4'])
ax.bar_label(bars, fmt='%.1f', fontsize=9, fontweight='bold')
ax.set_title('MAE (um) — 越低越好', fontsize=13, fontweight='bold')
ax.set_ylabel('um')
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', rotation=15)

# 子图3: R²
ax = axes[2]
vals = [bar_data[n]['R2'] for n in model_order]
bars = ax.bar(model_order, vals, color=['#d62728','#ff7f0e','#2ca02c','#9467bd','#8c564b','#1f77b4'])
ax.bar_label(bars, fmt='%.4f', fontsize=9, fontweight='bold')
ax.set_title('R² — 越高越好', fontsize=13, fontweight='bold')
ax.set_ylim(min(vals)*0.95, 1.01)
ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', rotation=15)

# 子图4: 三集对比 RMSE
ax = axes[3]
x = np.arange(len(model_order)); w = 0.25
for i, (dname, _) in enumerate(datasets):
    vals = [table[n][dname]['RMSE']*1000 for n in model_order]
    ax.bar(x + (i-1)*w, vals, w, label=dname, alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(model_order, rotation=15)
ax.set_title('RMSE — 训练/验证/测试', fontsize=13, fontweight='bold')
ax.set_ylabel('um'); ax.legend(fontsize=9); ax.grid(True, alpha=0.3, axis='y')

# 子图5: 训练vs测试 R²
ax = axes[4]
for n in model_order:
    ax.scatter([table[n]['训练']['R2']], [table[n]['测试']['R2']], s=100, label=n)
ax.plot([0.9,1], [0.9,1], 'k--', alpha=0.3)
ax.set_xlabel('训练 R²', fontsize=12); ax.set_ylabel('测试 R²', fontsize=12)
ax.set_title('泛化能力 (训练 vs 测试 R²)', fontsize=13, fontweight='bold')
ax.legend(fontsize=8, ncol=2); ax.grid(True, alpha=0.3)

# 子图6: 排名热力图
ax = axes[5]
ranks = np.zeros((4, len(model_order)))
for j, metric in enumerate(['RMSE','MAE','MSE']):
    vals = np.array([table[n]['测试'][metric] for n in model_order])
    ranks_metric = np.argsort(vals)  # 越小越好
    for k, idx in enumerate(ranks_metric):
        ranks[j, idx] = k + 1
# R2 排名（越大越好）
vals_r2 = np.array([table[n]['测试']['R2'] for n in model_order])
ranks_r2 = np.argsort(-vals_r2)
for k, idx in enumerate(ranks_r2):
    ranks[3, idx] = k + 1

im = ax.imshow(ranks, cmap='RdYlGn_r', aspect='auto')
ax.set_xticks(range(len(model_order))); ax.set_xticklabels(model_order, rotation=15, fontsize=9)
ax.set_yticks(range(4)); ax.set_yticklabels(['RMSE','MAE','MSE','R²'], fontsize=10)
ax.set_title('排名热力图 (1=最优)', fontsize=13, fontweight='bold')
for i in range(4):
    for j in range(len(model_order)):
        val = int(ranks[i,j])
        ax.text(j, i, val, ha='center', va='center', fontsize=10, fontweight='bold',
                color='white' if val <= 3 else 'black')
plt.colorbar(im, ax=ax, ticks=[1,2,3,4,5,6])

fig.suptitle('Sagnac + FP 位移传感 — 6种模型回归性能对比', fontsize=15, fontweight='bold', y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "model_comparison.png"), dpi=200, bbox_inches='tight')
print(f"\n已保存: model_comparison.png")

# ============ 三线表 for 论文 / Excel ============
# 同时输出 CSV 方便导入
csv_path = os.path.join(OUT_DIR, "model_comparison.csv")
with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['模型', '训练MSE', '训练RMSE(um)', '训练MAE(um)', '训练R2',
                '验证MSE', '验证RMSE(um)', '验证MAE(um)', '验证R2',
                '测试MSE', '测试RMSE(um)', '测试MAE(um)', '测试R2'])
    for name in model_order:
        r = table[name]
        w.writerow([name,
            f"{r['训练']['MSE']:.8f}", f"{r['训练']['RMSE']*1000:.2f}", f"{r['训练']['MAE']*1000:.2f}", f"{r['训练']['R2']:.4f}",
            f"{r['验证']['MSE']:.8f}", f"{r['验证']['RMSE']*1000:.2f}", f"{r['验证']['MAE']*1000:.2f}", f"{r['验证']['R2']:.4f}",
            f"{r['测试']['MSE']:.8f}", f"{r['测试']['RMSE']*1000:.2f}", f"{r['测试']['MAE']*1000:.2f}", f"{r['测试']['R2']:.4f}",
        ])
print(f"已保存: model_comparison.csv")

print("\n完成!")

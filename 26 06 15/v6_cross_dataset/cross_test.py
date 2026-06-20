"""
V3模型 → 跨数据集泛化测试
===========================================
训练: V3 (06.10, 11位点×30次, 好数据)
测试: 06.15 (21位点×100次, 含系统漂移)
"""

import csv, os, re, numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SRC_V3 = r"e:\claude\jour\caiji"
SRC_15 = r"E:\claude\jour\26 06 15\26 06 15"
OUT    = r"E:\claude\jour\26 06 15\v6_cross_dataset"
import os as _os; _os.makedirs(OUT, exist_ok=True)

FILES_V3 = [
    'spectrum_24.9C_0.0mm.csv','spectrum_24.9C_0.02mm.csv','spectrum_25.0C_0.04mm.csv',
    'spectrum_24.95C_0.06mm.csv','spectrum_24.9C_0.08mm.csv','spectrum_24.95C_0.1mm.csv',
    'spectrum_25.75C_0.12mm.csv','spectrum_25.0C_0.14mm.csv','spectrum_24.95C_0.16mm.csv',
    'spectrum_24.95C_0.18mm.csv','spectrum_24.9C_0.2mm.csv',
]

# ============ 加载 V3 (06.10) 好数据 ============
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

print("加载 V3 训练数据 (06.10, 好数据)...")
X_v3, y_v3 = [], []
for fn in FILES_V3:
    disp = float(re.search(r'_([\d.]+)mm', fn).group(1))
    _, mat = load_file(os.path.join(SRC_V3, fn))
    for s in mat: X_v3.append(s); y_v3.append(disp)
X_v3=np.array(X_v3); y_v3=np.array(y_v3)
print(f"V3: {X_v3.shape[0]}样本, 位移 {y_v3.min():.2f}~{y_v3.max():.2f}mm")

# 降采样
X_v3_ds = X_v3[:, ::4]
scaler = StandardScaler()
X_v3_scaled = scaler.fit_transform(X_v3_ds)

# 划分
X_tr, X_te, y_tr, y_te = train_test_split(X_v3_scaled, y_v3, test_size=0.15, random_state=42, stratify=y_v3)
val_frac = int(0.176*len(y_tr))/len(y_tr)
X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=val_frac, random_state=42, stratify=y_tr)
print(f"训练: {len(y_tr)}, 验证: {len(y_va)}, V3测试: {len(y_te)}")

# ============ 加载 06.15 漂移测试数据 ============
print("\n加载 06.15 测试数据...")
files_15 = sorted([f for f in os.listdir(SRC_15) if f.endswith('.csv')])
X_15, y_15 = [], []
for fn in files_15:
    disp = float(re.search(r'\(([\d.]+)mm\)', fn).group(1))
    _, mat = load_file(os.path.join(SRC_15, fn))
    for s in mat: X_15.append(s); y_15.append(disp)
X_15=np.array(X_15); y_15=np.array(y_15)
print(f"06.15: {X_15.shape[0]}样本, 位移 {y_15.min():.2f}~{y_15.max():.2f}mm")

# 用同一个 scaler 归一化
X_15_ds = X_15[:, ::4]
X_15_scaled = scaler.transform(X_15_ds)

# ============ ResCNN 模型 ============
class RB(nn.Module):
    def __init__(self,ic,oc,s=1):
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
        ls=[RB(ic,oc,s)]
        for _ in range(1,b): ls.append(RB(oc,oc))
        return nn.Sequential(*ls)
    def forward(self,x):
        x=self.stem(x); x=self.l1(x); x=self.l2(x); x=self.l3(x); return self.fc(self.gap(x).squeeze(-1))

# ============ 训练 ============
print("\n训练 ResCNN on V3 数据...")
X_tensor = torch.tensor(X_tr, dtype=torch.float32).unsqueeze(1).to(device)
y_tensor = torch.tensor(y_tr, dtype=torch.float32).view(-1,1).to(device)
X_vt = torch.tensor(X_va, dtype=torch.float32).unsqueeze(1).to(device)
y_vt = torch.tensor(y_va, dtype=torch.float32).view(-1,1).to(device)
X_et = torch.tensor(X_te, dtype=torch.float32).unsqueeze(1).to(device)
y_et = torch.tensor(y_te, dtype=torch.float32).view(-1,1).to(device)
X_15t = torch.tensor(X_15_scaled, dtype=torch.float32).unsqueeze(1).to(device)

model = ResCNN().to(device)
opt = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=20)
dl = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=32, shuffle=True)
best_vl = float('inf'); best_st = None

for ep in range(120):
    model.train()
    for xb, yb in dl: opt.zero_grad(); l=nn.MSELoss()(model(xb), yb); l.backward(); opt.step()
    model.eval()
    with torch.no_grad(): vl = nn.MSELoss()(model(X_vt), y_vt).item()
    sch.step(vl)
    if vl < best_vl: best_vl = vl; best_st = model.state_dict().copy()
    if ep % 30 == 0 or ep == 119:
        with torch.no_grad():
            tr_rmse = np.sqrt(nn.MSELoss()(model(X_tensor), y_tensor).item())*1000
        print(f"  Epoch {ep:3d} | Train RMSE={tr_rmse:.1f}um | Val Loss={vl:.6f}")

model.load_state_dict(best_st)
model.eval()

# ============ 推理 ============
with torch.no_grad():
    p_v3_train = model(X_tensor).cpu().numpy().flatten()
    p_v3_test  = model(X_et).cpu().numpy().flatten()
    p_15       = model(X_15t).cpu().numpy().flatten()

# ============ 结果 ============
print("\n" + "="*70)
print("  V3训 → 跨数据集测试")
print("="*70)
print(f"  {'数据集':<18} {'RMSE(um)':>10} {'MAE(um)':>10} {'R2':>8}")
print("-"*50)

for name, pred, true in [
    ('V3训练集', p_v3_train, y_tr),
    ('V3测试集', p_v3_test, y_te),
    ('06.15全量', p_15, y_15),
]:
    rmse=round(np.sqrt(mean_squared_error(true, pred))*1000,1)
    mae=round(mean_absolute_error(true, pred)*1000,1)
    r2=r2_score(true, pred)
    print(f"  {name:<18} {rmse:>10.1f} {mae:>10.1f} {r2:>8.4f}")

# 按07.15各个位移单独统计
print(f"\n  --- 06.15 各位移位点精度 ---")
print(f"  {'位移(mm)':<10} {'预测均值(mm)':<14} {'Std(um)':<10} {'MAE(um)':<10}")
print("-"*50)
for dv in sorted(set(y_15)):
    mask = y_15 == dv
    preds = p_15[mask]
    print(f"  {dv:<10.2f} {preds.mean():<14.4f} {preds.std()*1000:<10.1f} {np.mean(np.abs(preds-dv))*1000:<10.1f}")

# 平均平滑 vs 原始
print(f"\n  --- 平均效果 ---")
avg_by_disp = {}
for dv in sorted(set(y_15)):
    mask = y_15 == dv
    avg_by_disp[dv] = p_15[mask].mean()

avg_rmse = np.sqrt(mean_squared_error(
    [list(avg_by_disp.values())], 
    [list(avg_by_disp.keys())]
))
print(f"  100次平均后 RMSE: {avg_rmse*1000:.1f} um")

# 直观对比
print("\n" + "="*70)
print("  核心结论")
print("="*70)
v3_tr_rmse = np.sqrt(mean_squared_error(y_tr, p_v3_train))*1000
v3_te_rmse = np.sqrt(mean_squared_error(y_te, p_v3_test))*1000
x15_rmse   = np.sqrt(mean_squared_error(y_15, p_15))*1000
print(f"  V3训练 RMSE:  {v3_tr_rmse:.1f} um  (内部分布)")
print(f"  V3测试 RMSE:  {v3_te_rmse:.1f} um  (内部分布)")
print(f"  06.15 RMSE:   {x15_rmse:.1f} um  (跨数据集)")
print(f"  泛化损失:     +{x15_rmse-v3_te_rmse:.1f} um")
gain = (x15_rmse - 29.3)/29.3*100 if x15_rmse < 29.3 else float('inf')
print(f"  vs V5(在06.15上训练): {x15_rmse:.1f} vs 29.3 um (提升 {gain:.0f}%)")

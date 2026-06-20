"""
V7: 06.15数据 — 前20次 vs 全100次 对比
===========================================
21位点, 0.01mm步进, 组级切分
"""

import csv, os, re, numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SRC = r"E:\claude\jour\26 06 15\26 06 15"
OUT = r"E:\claude\jour\26 06 15\v7_multi_slice"
os.makedirs(OUT, exist_ok=True)

# ============ 数据加载 ============
def load_slice(fp, n_max=None):
    """加载文件的前 n_max 次扫描"""
    wl, ii = [], []
    with open(fp) as f:
        next(f)
        for r in csv.reader(f): wl.append(float(r[0])); ii.append(float(r[1]))
    wl=np.array(wl); ii=np.array(ii)
    e=[0]
    for j in range(1,len(wl)):
        if wl[j]<wl[j-1]: e.append(j)
    e.append(len(wl))
    pts=e[1]-e[0]; n_all=len(e)-1
    n = min(n_max, n_all) if n_max else n_all
    m=np.zeros((n,pts))
    for j in range(n): m[j]=ii[e[j]:e[j+1]]
    return wl[:pts], m

files = sorted([f for f in os.listdir(SRC) if f.endswith('.csv')])
all_disps = sorted(set(float(re.search(r'\(([\d.]+)mm\)',fn).group(1)) for fn in files))

# ============ 模型 ============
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
        self.fc=nn.Sequential(nn.Dropout(0.4),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.3),nn.Linear(64,1))
    def _l(self,ic,oc,b,s):
        ls=[RB(ic,oc,s)]
        for _ in range(1,b): ls.append(RB(oc,oc))
        return nn.Sequential(*ls)
    def forward(self,x):
        x=self.stem(x); x=self.l1(x); x=self.l2(x); x=self.l3(x); return self.fc(self.gap(x).squeeze(-1))

class SimpleCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv1d(1,32,7,2,3,bias=False),nn.BatchNorm1d(32),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1),
            nn.Conv1d(32,64,5,2,2,bias=False),nn.BatchNorm1d(64),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1),
            nn.Conv1d(64,128,3,2,1,bias=False),nn.BatchNorm1d(128),nn.ReLU(inplace=True),nn.AdaptiveAvgPool1d(1))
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

# ============ 运行一个设置 ============
def run_config(config_name, n_scans, epochs=120):
    print(f"\n{'='*60}")
    print(f"  [{config_name}: 前{n_scans}次扫描]")
    print(f"{'='*60}")

    # 加载
    X_list, y_list = [], []
    for fn in files:
        disp = float(re.search(r'\(([\d.]+)mm\)', fn).group(1))
        _, mat = load_slice(os.path.join(SRC, fn), n_scans)
        for s in mat: X_list.append(s); y_list.append(disp)
    X=np.array(X_list); y=np.array(y_list)
    total = X.shape[0]
    print(f"  样本: {total}, 位移: {y.min():.2f}~{y.max():.2f}")

    # 降采样 + 归一化
    X_ds = X[:, ::4]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_ds)

    # 组级切分
    n_pos = n_scans  # 每位置的扫描数
    groups = np.repeat(np.arange(21), n_pos)
    np.random.seed(42)
    test_idx = np.random.choice(21, size=3, replace=False)
    remain = [g for g in range(21) if g not in test_idx]
    val_idx = np.random.choice(remain, size=3, replace=False)
    tr_idx = [g for g in remain if g not in val_idx]

    tr_mask = np.isin(groups, tr_idx)
    va_mask = np.isin(groups, val_idx)
    te_mask = np.isin(groups, test_idx)

    X_tr, y_tr = X_scaled[tr_mask], y[tr_mask]
    X_va, y_va = X_scaled[va_mask], y[va_mask]
    X_te, y_te = X_scaled[te_mask], y[te_mask]
    print(f"  训练: {len(y_tr)}({len(tr_idx)}组) 验证: {len(y_va)} 测试: {len(y_te)}")

    def train_dl(model, name):
        print(f"    [{name}] ...", flush=True, end=' ')
        m=model.to(device)
        Xt=torch.tensor(X_tr,dtype=torch.float32).unsqueeze(1).to(device)
        yt=torch.tensor(y_tr,dtype=torch.float32).view(-1,1).to(device)
        Xv=torch.tensor(X_va,dtype=torch.float32).unsqueeze(1).to(device)
        yv=torch.tensor(y_va,dtype=torch.float32).view(-1,1).to(device)
        Xe=torch.tensor(X_te,dtype=torch.float32).unsqueeze(1).to(device)
        ye=torch.tensor(y_te,dtype=torch.float32).view(-1,1).to(device)
        opt=optim.Adam(m.parameters(),lr=0.001,weight_decay=1e-5)
        sch=optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=0.5,patience=20)
        dl=DataLoader(TensorDataset(Xt,yt),batch_size=64,shuffle=True)
        vd=DataLoader(TensorDataset(Xv,yv),batch_size=64)
        best_vl=float('inf'); best_st=None
        for ep in range(epochs):
            m.train()
            for xb,yb in dl: opt.zero_grad(); l=nn.MSELoss()(m(xb),yb); l.backward(); opt.step()
            m.eval(); vl=0
            with torch.no_grad():
                for xb,yb in vd: vl+=nn.MSELoss()(m(xb),yb).item()*xb.size(0)
            vl/=len(vd.dataset); sch.step(vl)
            if vl<best_vl: best_vl=vl; best_st=m.state_dict().copy()
        m.load_state_dict(best_st); m.eval()
        with torch.no_grad():
            ptr=m(Xt).cpu().numpy().flatten()
            pva=m(Xv).cpu().numpy().flatten()
            pte=m(Xe).cpu().numpy().flatten()
        te_rmse=np.sqrt(mean_squared_error(y_te,pte))*1000
        print(f"RMSE={te_rmse:.1f}um")
        return ptr, pva, pte

    result = {}
    result['ResCNN']    = train_dl(ResCNN(), "ResCNN")
    result['CNN']       = train_dl(SimpleCNN(), "CNN")
    result['LSTM']      = train_dl(LSTMModel(), "LSTM")
    result['CNN+LSTM']  = train_dl(CNNLSTM(), "CNN+LSTM")

    print("    [SVM] ...", flush=True, end=' ')
    svm=SVR(kernel='rbf',C=10,gamma='scale',epsilon=0.001)
    svm.fit(X_tr,y_tr)
    result['SVM']=(svm.predict(X_tr),svm.predict(X_va),svm.predict(X_te))
    print(f"RMSE={np.sqrt(mean_squared_error(y_te,result['SVM'][2]))*1000:.1f}um")

    print("    [GB] ...", flush=True, end=' ')
    gb=GradientBoostingRegressor(n_estimators=200,learning_rate=0.05,max_depth=5,random_state=42)
    gb.fit(X_tr,y_tr)
    result['GB']=(gb.predict(X_tr),gb.predict(X_va),gb.predict(X_te))
    print(f"RMSE={np.sqrt(mean_squared_error(y_te,result['GB'][2]))*1000:.1f}um")

    # 计算指标
    metrics = {}
    for name,(ptr,pva,pte) in result.items():
        metrics[name] = {
            'Tr': {'RMSE': np.sqrt(mean_squared_error(y_tr,ptr))*1000, 'R2': r2_score(y_tr,ptr)},
            'Va': {'RMSE': np.sqrt(mean_squared_error(y_va,pva))*1000, 'R2': r2_score(y_va,pva)},
            'Te': {'RMSE': np.sqrt(mean_squared_error(y_te,pte))*1000, 'R2': r2_score(y_te,pte)},
        }
    return metrics, total

# ============ 运行两个配置 ============
print("="*60)
print("  V7: 06.15数据 — 前20次 vs 全100次")
print("="*60)

m20, t20 = run_config("Slice-20", 20, 120)
m100, t100 = run_config("Slice-100", 100, 120)

# ============ 三线表 ============
order = ['ResCNN', 'CNN', 'LSTM', 'CNN+LSTM', 'SVM', 'GB']
print("\n" + "="*120)
print("                                    三  线  表")
print("="*120)
print("  表1  06.15 Sagnac+FP 位移传感 — 前20次 vs 全100次扫描 ─ 各模型对比")
print("="*120)
print(f"  {'模型':<16} {'20次-RMSE':>10} {'20次-R2':>8} {'20次-训练R2':>10} | {'100次-RMSE':>10} {'100次-R2':>8} {'100次-训练R2':>10}")
print("─"*120)
best20_rmse = min(m20[n]['Te']['RMSE'] for n in order)
best100_rmse = min(m100[n]['Te']['RMSE'] for n in order)
for n in order:
    r20 = m20[n]; r100 = m100[n]
    f20 = "★" if r20['Te']['RMSE'] == best20_rmse else " "
    f100 = "★" if r100['Te']['RMSE'] == best100_rmse else " "
    print(f"  {f20}{n:<14} {r20['Te']['RMSE']:>10.1f} {r20['Te']['R2']:>8.4f} {r20['Tr']['R2']:>10.4f} | "
          f"{f100}{r100['Te']['RMSE']:>10.1f} {r100['Te']['R2']:>8.4f} {r100['Tr']['R2']:>10.4f}")
print("─"*120)

# 改善幅度
print(f"\n  扫描数缩减带来的效果:")
for n in order:
    r20 = m20[n]['Te']['RMSE']; r100 = m100[n]['Te']['RMSE']
    change = (r100 - r20)/r100*100 if r100>0 else 0
    bar = '↑'*int(max(0,change/2)) + '↓'*int(max(0, -change/2))
    print(f"  {n:<16} {r100:>6.1f} → {r20:>6.1f} um  ({change:+5.0f}%) {bar}")
print("═"*120)

# ============ 可视化 ============
fig, axes = plt.subplots(2, 3, figsize=(18, 11)); axes = axes.flatten()
colors = ['#d62728','#ff7f0e','#2ca02c','#9467bd','#1f77b4','#8c564b']

# 1. RMSE bar: 20 vs 100
ax = axes[0]; x=np.arange(len(order)); w=0.35
b1=ax.bar(x-w/2, [m20[n]['Te']['RMSE'] for n in order], w, label='前20次', color='#2ca02c', alpha=0.85)
b2=ax.bar(x+w/2, [m100[n]['Te']['RMSE'] for n in order], w, label='全100次', color='#d62728', alpha=0.85)
ax.bar_label(b1, fmt='%.1f', fontsize=7, fontweight='bold')
ax.bar_label(b2, fmt='%.1f', fontsize=7, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(order, rotation=15)
ax.set_title('测试 RMSE: 前20次 vs 全100次', fontsize=13, fontweight='bold')
ax.set_ylabel('um'); ax.legend(fontsize=10); ax.grid(True, alpha=0.3, axis='y')

# 2. R2 bar: 20 vs 100
ax = axes[1]
b1=ax.bar(x-w/2, [m20[n]['Te']['R2'] for n in order], w, label='前20次', color='#2ca02c', alpha=0.85)
b2=ax.bar(x+w/2, [m100[n]['Te']['R2'] for n in order], w, label='全100次', color='#d62728', alpha=0.85)
ax.bar_label(b1, fmt='%.3f', fontsize=7, fontweight='bold')
ax.bar_label(b2, fmt='%.3f', fontsize=7, fontweight='bold')
ax.set_xticks(x); ax.set_xticklabels(order, rotation=15)
ax.set_title('测试 R2: 前20次 vs 全100次', fontsize=13, fontweight='bold')
ax.set_ylim(0, 1.05); ax.legend(fontsize=10); ax.grid(True, alpha=0.3, axis='y')

# 3. 改善幅度
ax = axes[2]
changes = [(m100[n]['Te']['RMSE']-m20[n]['Te']['RMSE'])/m100[n]['Te']['RMSE']*100 for n in order]
bars = ax.bar(order, changes, color=['#2ca02c' if c>0 else '#d62728' for c in changes])
ax.bar_label(bars, fmt='%+.0f%%', fontsize=9, fontweight='bold')
ax.set_title('质量改善幅度 (%)', fontsize=13, fontweight='bold')
ax.axhline(0, color='black', lw=0.8); ax.grid(True, alpha=0.3, axis='y')
ax.tick_params(axis='x', rotation=15)

# 4. 训练 vs 测试 R2 (前20次)
ax = axes[3]
for i,n in enumerate(order):
    ax.scatter([m20[n]['Tr']['R2']], [m20[n]['Te']['R2']], s=100, color=colors[i], label=n)
ax.plot([0.7,1],[0.7,1],'k--',alpha=0.3)
ax.set_xlabel('训练R2',fontsize=12); ax.set_ylabel('测试R2',fontsize=12)
ax.set_title('前20次: 泛化能力',fontsize=13,fontweight='bold')
ax.legend(fontsize=7,ncol=2); ax.grid(True,alpha=0.3)

# 5. 训练 vs 测试 R2 (全100次)
ax = axes[4]
for i,n in enumerate(order):
    ax.scatter([m100[n]['Tr']['R2']], [m100[n]['Te']['R2']], s=100, color=colors[i], label=n)
ax.plot([0.7,1],[0.7,1],'k--',alpha=0.3)
ax.set_xlabel('训练R2',fontsize=12); ax.set_ylabel('测试R2',fontsize=12)
ax.set_title('全100次: 泛化能力',fontsize=13,fontweight='bold')
ax.legend(fontsize=7,ncol=2); ax.grid(True,alpha=0.3)

# 6. 样本数 vs 性能
ax = axes[5]
for i,n in enumerate(order):
    ax.plot([t20, t100], [m20[n]['Te']['RMSE'], m100[n]['Te']['RMSE']],
            'o-', color=colors[i], label=n, markersize=6)
ax.set_xlabel('样本数',fontsize=12); ax.set_ylabel('测试RMSE(um)',fontsize=12)
ax.set_title('样本增多 ≠ 性能提升',fontsize=13,fontweight='bold')
ax.legend(fontsize=7,ncol=2); ax.grid(True,alpha=0.3)

fig.suptitle('06.15 Sagnac+FP — 前20次 vs 全100次扫描 6模型对比',fontsize=15,fontweight='bold',y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(OUT,"comparison.png"),dpi=200,bbox_inches='tight')
print(f"\n已保存: comparison.png")

# CSV
csv_path = os.path.join(OUT, "comparison.csv")
with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['模型','20次-样本','20次-训练RMSE','20次-测试RMSE','20次-测试R2',
                '100次-样本','100次-训练RMSE','100次-测试RMSE','100次-测试R2'])
    for n in order:
        w.writerow([n, t20, f"{m20[n]['Tr']['RMSE']:.1f}", f"{m20[n]['Te']['RMSE']:.1f}", f"{m20[n]['Te']['R2']:.4f}",
                    t100, f"{m100[n]['Tr']['RMSE']:.1f}", f"{m100[n]['Te']['RMSE']:.1f}", f"{m100[n]['Te']['R2']:.4f}"])
print(f"已保存: comparison.csv")

print(f"\n{'='*50}")
print(f"  V7 完成! 保存到: {OUT}")
print(f"{'='*50}")

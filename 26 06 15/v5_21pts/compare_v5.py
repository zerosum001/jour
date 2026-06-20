"""
V5: 21位点×100次=2100样本，含系统漂移 — 6模型对比
===========================================================
数据: Sagnac + FP腔, 21位点 (0~0.20mm, 步进0.01mm), 每点100次扫描
特征: 100次扫描有显著漂移，检验DL模型抗漂移能力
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
SRC = r"E:\claude\jour\26 06 15\26 06 15"
OUT = r"E:\claude\jour\26 06 15\v5_21pts"
os.makedirs(OUT, exist_ok=True)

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
    e.append(len(wl))
    pts=e[1]-e[0]; n=len(e)-1
    m=np.zeros((n,pts))
    for j in range(n): m[j]=ii[e[j]:e[j+1]]
    return wl[:pts], m

files = sorted([f for f in os.listdir(SRC) if f.endswith('.csv')])
print("加载数据...")
X_list, y_list = [], []
for fn in files:
    disp = float(re.search(r'\(([\d.]+)mm\)', fn).group(1))
    _, mat = load_file(os.path.join(SRC, fn))
    for s in mat: X_list.append(s); y_list.append(disp)

X_raw = np.array(X_list)
y_all = np.array(y_list)
print(f"总样本: {X_raw.shape[0]}, 点数: {X_raw.shape[1]}, 位移: {y_all.min():.2f}~{y_all.max():.2f}")

# 降采样
X_ds = X_raw[:, ::4]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_ds)

# 划分 (组级: 每100次扫描属于同一位置)
groups = np.repeat(np.arange(21), 100)
np.random.seed(42)
test_groups = np.random.choice(21, size=3, replace=False)
val_groups  = np.random.choice([g for g in range(21) if g not in test_groups], size=3, replace=False)
train_groups = [g for g in range(21) if g not in test_groups and g not in val_groups]

test_mask = np.isin(groups, test_groups)
val_mask  = np.isin(groups, val_groups)
tr_mask  = ~test_mask & ~val_mask

X_tr, y_tr = X_scaled[tr_mask], y_all[tr_mask]
X_va, y_va = X_scaled[val_mask], y_all[val_mask]
X_te, y_te = X_scaled[test_mask], y_all[test_mask]
print(f"训练: {len(y_tr)} ({len(train_groups)}组), 验证: {len(y_va)} ({len(val_groups)}组), 测试: {len(y_te)} ({len(test_groups)}组)")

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

def train_dl(model, name, epochs=120):
    print(f"  [{name}] ...", flush=True)
    Xt=torch.tensor(X_tr,dtype=torch.float32).unsqueeze(1).to(device)
    yt=torch.tensor(y_tr,dtype=torch.float32).view(-1,1).to(device)
    Xv=torch.tensor(X_va,dtype=torch.float32).unsqueeze(1).to(device)
    yv=torch.tensor(y_va,dtype=torch.float32).view(-1,1).to(device)
    Xe=torch.tensor(X_te,dtype=torch.float32).unsqueeze(1).to(device)
    ye=torch.tensor(y_te,dtype=torch.float32).view(-1,1).to(device)
    model=model.to(device)
    opt=optim.Adam(model.parameters(),lr=0.001,weight_decay=1e-5)
    sch=optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',factor=0.5,patience=20)
    dl=DataLoader(TensorDataset(Xt,yt),batch_size=64,shuffle=True)
    vd=DataLoader(TensorDataset(Xv,yv),batch_size=64)
    best=float('inf'); best_st=None
    for ep in range(epochs):
        model.train()
        for xb,yb in dl: opt.zero_grad(); l=nn.MSELoss()(model(xb),yb); l.backward(); opt.step()
        model.eval(); vl=0
        with torch.no_grad():
            for xb,yb in vd: vl+=nn.MSELoss()(model(xb),yb).item()*xb.size(0)
        vl/=len(vd.dataset); sch.step(vl)
        if vl<best: best=vl; best_st=model.state_dict().copy()
    model.load_state_dict(best_st); model.eval()
    with torch.no_grad():
        return model(Xt).cpu().numpy().flatten(), model(Xv).cpu().numpy().flatten(), model(Xe).cpu().numpy().flatten()

# ============ 训练 ============
results = {}
print("\n[1/6] ResCNN", flush=True); results['ResCNN'] = train_dl(ResCNN(), "ResCNN")
print("[2/6] CNN", flush=True); results['CNN'] = train_dl(SimpleCNN(), "CNN")
print("[3/6] LSTM", flush=True); results['LSTM'] = train_dl(LSTMModel(), "LSTM")
print("[4/6] CNN+LSTM", flush=True); results['CNN+LSTM'] = train_dl(CNNLSTM(), "CNN+LSTM")
print("[5/6] SVM", flush=True)
svm=SVR(kernel='rbf',C=10,gamma='scale',epsilon=0.001)
svm.fit(X_tr,y_tr)
results['SVM']=(svm.predict(X_tr),svm.predict(X_va),svm.predict(X_te))
print("[6/6] GB", flush=True)
gb=GradientBoostingRegressor(n_estimators=200,learning_rate=0.05,max_depth=5,random_state=42)
gb.fit(X_tr,y_tr)
results['GB']=(gb.predict(X_tr),gb.predict(X_va),gb.predict(X_te))

# ============ 评估 ============
datasets=[('训练',y_tr),('验证',y_va),('测试',y_te)]
table={}
for name,(ptr,pva,pte) in results.items():
    row={}
    for (dn,yt),p in zip(datasets,[ptr,pva,pte]):
        row[dn]={'MSE':mean_squared_error(yt,p),'RMSE':np.sqrt(mean_squared_error(yt,p)),
                 'MAE':mean_absolute_error(yt,p),'R2':r2_score(yt,p)}
    table[name]=row

order=['ResCNN','CNN','LSTM','CNN+LSTM','SVM','GB']
print("\n"+"="*100)
print("                                      三 线 表")
print("="*100)
print("  表1  21位点×100次=2100样本 (含系统漂移) — 各模型回归性能对比")
print("="*100)
print(f"  {'模型':<16} {'RMSE(um)':>10} {'MAE(um)':>10} {'R2':>8}  |  {'训练RMSE':>10} {'训练R2':>8}  {'相对误差':>8}")
print("-"*100)
best=None
for n in order:
    r=table[n]
    te=round(r['测试']['RMSE']*1000,2); tr=round(r['训练']['RMSE']*1000,1)
    ma=round(r['测试']['MAE']*1000,2); r2=r['测试']['R2']; tr2=r['训练']['R2']
    rel=f"{te/200:.1f}%"
    flag=" ★" if best is None or te<float(best.split()[0]) else "  "
    if best is None or te<float(best.split()[0]): best=f"{te} {n}"
    print(f"  {flag}{n:<14} {te:>10.2f} {ma:>10.2f} {r2:>8.4f}  |  {tr:>10.1f} {tr2:>8.4f}  {rel:>8}")
print("-"*100)
print(f"  ★ 最优: {best} | 21位点 2100样本 | 含系统漂移 | 组级切分无泄漏")
print("="*100)

# V3 vs V4 vs V5 对比
print(f"\n{'='*80}")
print(f"  跨版本对比 (测试RMSE um)")
print(f"{'='*80}")
print(f"  {'模型':<16} {'V3(11pts)':>10} {'V4(+增强)':>10} {'V5(21pts+漂移)':>14} {'趋势':>8}")
print("-"*65)
v3={'ResCNN':7.39,'CNN':6.06,'LSTM':61.33,'CNN+LSTM':10.01,'SVM':2.42,'GB':10.72}
v4={'ResCNN':5.23,'CNN':6.64,'LSTM':7.16,'CNN+LSTM':7.29,'SVM':2.82,'GB':5.46}
for n in order:
    v3v=round(v3[n],1) if n in v3 else '-'; v4v=round(v4[n],1) if n in v4 else '-'
    v5v=round(table[n]['测试']['RMSE']*1000,1)
    trend=""
    if isinstance(v4v,float) and v5v<v4v: trend="↑ 改善"
    elif isinstance(v4v,float) and v5v>v4v: trend="↓ 恶化"
    elif v4v=='-': trend="NEW"
    print(f"  {n:<16} {str(v3v):>10} {str(v4v):>10} {v5v:>14.1f} {trend:>8}")

# CSV
csv_path = os.path.join(OUT, "model_comparison.csv")
with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['模型','训练MSE','训练RMSE(um)','训练MAE(um)','训练R2',
                '验证MSE','验证RMSE(um)','验证MAE(um)','验证R2',
                '测试MSE','测试RMSE(um)','测试MAE(um)','测试R2'])
    for n in order:
        r=table[n]
        w.writerow([n,
            f"{r['训练']['MSE']:.8f}",f"{r['训练']['RMSE']*1000:.2f}",f"{r['训练']['MAE']*1000:.2f}",f"{r['训练']['R2']:.4f}",
            f"{r['验证']['MSE']:.8f}",f"{r['验证']['RMSE']*1000:.2f}",f"{r['验证']['MAE']*1000:.2f}",f"{r['验证']['R2']:.4f}",
            f"{r['测试']['MSE']:.8f}",f"{r['测试']['RMSE']*1000:.2f}",f"{r['测试']['MAE']*1000:.2f}",f"{r['测试']['R2']:.4f}"])

# 可视化
fig,axes=plt.subplots(2,3,figsize=(18,11)); axes=axes.flatten()
colors=['#d62728','#ff7f0e','#2ca02c','#9467bd','#1f77b4','#8c564b']

# RMSE bar
ax=axes[0]; vals=[table[n]['测试']['RMSE']*1000 for n in order]
bars=ax.bar(order,vals,color=colors)
ax.bar_label(bars,fmt='%.1f',fontsize=9,fontweight='bold')
ax.set_title('RMSE (um) — 越低越好',fontsize=13,fontweight='bold')
ax.grid(True,alpha=0.3,axis='y'); ax.tick_params(axis='x',rotation=15)

# MAE bar
ax=axes[1]; vals=[table[n]['测试']['MAE']*1000 for n in order]
bars=ax.bar(order,vals,color=colors)
ax.bar_label(bars,fmt='%.1f',fontsize=9,fontweight='bold')
ax.set_title('MAE (um)',fontsize=13,fontweight='bold')
ax.grid(True,alpha=0.3,axis='y'); ax.tick_params(axis='x',rotation=15)

# R2 bar
ax=axes[2]; vals=[table[n]['测试']['R2'] for n in order]
bars=ax.bar(order,vals,color=colors)
ax.bar_label(bars,fmt='%.4f',fontsize=9,fontweight='bold')
ax.set_title('R2 — 越高越好',fontsize=13,fontweight='bold')
ax.set_ylim(min(vals)*0.9,1.01); ax.grid(True,alpha=0.3,axis='y'); ax.tick_params(axis='x',rotation=15)

# 跨版本对比
ax=axes[3]; x=np.arange(len(order)); w=0.25
for i,(label,v) in enumerate([('V3(11pts)',v3),('V4(+增强)',v4)]):
    vals=[v[n]*1000 if n in v else 0 for n in order]
    ax.bar(x+(i-0.75)*w,vals,w,label=label,alpha=0.85)
v5v=[table[n]['测试']['RMSE']*1000 for n in order]
ax.bar(x+0.75*w,v5v,w,label='V5(21pts)',alpha=0.85,color='#2ca02c')
ax.set_xticks(x); ax.set_xticklabels(order,rotation=15)
ax.set_title('V3→V4→V5 RMSE 演变',fontsize=13,fontweight='bold')
ax.set_ylabel('RMSE (um)'); ax.legend(fontsize=9); ax.grid(True,alpha=0.3,axis='y')

# 泛化
ax=axes[4]
for i,n in enumerate(order):
    ax.scatter([table[n]['训练']['R2']],[table[n]['测试']['R2']],s=120,color=colors[i],label=n)
ax.plot([0.7,1],[0.7,1],'k--',alpha=0.3)
ax.set_xlabel('训练 R2',fontsize=12); ax.set_ylabel('测试 R2',fontsize=12)
ax.set_title('泛化能力',fontsize=13,fontweight='bold')
ax.legend(fontsize=7,ncol=2); ax.grid(True,alpha=0.3)

# 样本规模 vs 性能
ax=axes[5]
x_labels=['V3\n(330)','V4\n(1650\n增强)','V5\n(2100\n漂移)']
v3_vals=[v3[n] if n in v3 else 0 for n in ['ResCNN','CNN','SVM']]
v4_vals=[v4[n] if n in v4 else 0 for n in ['ResCNN','CNN','SVM']]
v5_vals=[table[n]['测试']['RMSE']*1000 for n in ['ResCNN','CNN','SVM']]
ax.plot(['V3','V4','V5'],v3_vals,'o-',label='ResCNN',markersize=8,color='#d62728')
ax.plot(['V3','V4','V5'],v4_vals,'s-',label='CNN',markersize=8,color='#ff7f0e')
ax.plot(['V3','V4','V5'],v5_vals,'D-',label='SVM',markersize=8,color='#1f77b4')
ax.set_title('样本规模 vs RMSE',fontsize=13,fontweight='bold')
ax.set_ylabel('RMSE (um)'); ax.legend(fontsize=9); ax.grid(True,alpha=0.3)

fig.suptitle('21位点×100次 Sagnac+FP 位移传感 (含系统漂移)',fontsize=15,fontweight='bold',y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(OUT,"model_comparison.png"),dpi=200,bbox_inches='tight')
print(f"\n已保存: model_comparison.png")

print(f"\n{'='*50}")
print(f"  V5 完成! 保存到: {OUT}")
print(f"{'='*50}")

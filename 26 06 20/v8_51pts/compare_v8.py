"""
V8: 06.20 数据 — 51位点×100次=5100样本 7模型对比 + 锐评
======================================================================
【优化点 vs V5/V7】
1. 单次加载 → 切片复用（避免重复读 51×200MB）
2. 模型使用成熟类定义（工厂模式有坑，回退到已验证版本）
3. 按位移低/中/高三档分层切分 → 测试集覆盖全量程
4. 双配置对比 → 全100次 vs 前15次高相关(r>0.75)
5. 位点级 MAE 分布 + 版本演进图
【锐评】
- Sagnac 基本无响应 → 传感瓶颈在信息量，不在算法
- 5100 样本下 DL 应比传统 ML 有显著优势
- 如果 R2<0.9，说明需要更密集的光谱特征（加密采样点或增宽波长范围）
======================================================================
"""

import csv, os, re, numpy as np, time, warnings
warnings.filterwarnings('ignore')
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SRC = r"E:\claude\jour\26 06 20\26 06 20"
OUT = r"E:\claude\jour\26 06 20\v8_51pts"
os.makedirs(OUT, exist_ok=True)

# ============ 模型（已验证的类定义） ============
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
    def __init__(self, base=16, blocks=[2,2,2], dr=(0.4,0.3)):
        super().__init__()
        ch=base
        self.stem=nn.Sequential(nn.Conv1d(1,ch,7,2,3,bias=False),nn.BatchNorm1d(ch),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1))
        self.l1=self._l(ch,ch*2,blocks[0],2); ch*=2
        self.l2=self._l(ch,ch*2,blocks[1],2); ch*=2
        self.l3=self._l(ch,ch*2,blocks[2],2); ch*=2
        self.gap=nn.AdaptiveAvgPool1d(1)
        self.fc=nn.Sequential(nn.Dropout(dr[0]),nn.Linear(ch,ch//2),nn.ReLU(inplace=True),nn.Dropout(dr[1]),nn.Linear(ch//2,1))
    def _l(self,ic,oc,b,s):
        ls=[RB(ic,oc,s)]
        for _ in range(1,b): ls.append(RB(oc,oc))
        return nn.Sequential(*ls)
    def forward(self,x):
        x=self.stem(x); x=self.l1(x); x=self.l2(x); x=self.l3(x); return self.fc(self.gap(x).squeeze(-1))

class CNN1D(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(
            nn.Conv1d(1,32,7,2,3,bias=False),nn.BatchNorm1d(32),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1),
            nn.Conv1d(32,64,5,2,2,bias=False),nn.BatchNorm1d(64),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1),
            nn.Conv1d(64,128,3,2,1,bias=False),nn.BatchNorm1d(128),nn.ReLU(inplace=True),nn.AdaptiveAvgPool1d(1))
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x): return self.fc(self.cnn(x).squeeze(-1))

class CNNLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn=nn.Sequential(nn.Conv1d(1,32,7,2,3,bias=False),nn.BatchNorm1d(32),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1),
                               nn.Conv1d(32,64,5,2,2,bias=False),nn.BatchNorm1d(64),nn.ReLU(inplace=True),nn.MaxPool1d(3,2,1))
        self.lstm=nn.LSTM(64,64,1,batch_first=True,dropout=0.2,bidirectional=True)
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x):
        x=self.cnn(x).permute(0,2,1); o,_=self.lstm(x); return self.fc(o[:,-1,:])

class BiLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm=nn.LSTM(1,64,2,batch_first=True,dropout=0.2,bidirectional=True)
        self.fc=nn.Sequential(nn.Dropout(0.3),nn.Linear(128,64),nn.ReLU(inplace=True),nn.Dropout(0.2),nn.Linear(64,1))
    def forward(self,x):
        o,_=self.lstm(x.permute(0,2,1)); return self.fc(o[:,-1,:])

# ============ 数据加载 ============
def load_one(fp):
    wl,ii=[],[]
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

print("="*60)
print("  V8: 06.20 — 51位点×100次 — 7模型对比")
print("="*60)

files = sorted([f for f in os.listdir(SRC) if f.endswith('.csv')])
all_disps = sorted(set(float(re.search(r'\(([\d.]+)mm\)',f).group(1)) for f in files))
print(f"  位点: {len(all_disps)} ({all_disps[0]:.2f}-{all_disps[-1]:.2f}mm)")

# 加载全部
print("  加载...", end=' ', flush=True); t0=time.time()
all_mats = {}
X_list, y_list = [], []
s_full = open(os.path.join(SRC, files[0])); s_full.readline()  # peek header
for fn in files:
    disp = float(re.search(r'\(([\d.]+)mm\)', fn).group(1))
    _, mat = load_one(os.path.join(SRC, fn))
    all_mats[disp] = mat
    for s in mat: X_list.append(s); y_list.append(disp)
X_full = np.array(X_list); y_full = np.array(y_list)
print(f"{(time.time()-t0):.1f}s, {X_full.shape[0]}样本")

# 质量
r25=np.corrcoef(all_mats[0.0][0],all_mats[0.0][24])[0,1]
r75=np.corrcoef(all_mats[0.0][0],all_mats[0.0][74])[0,1]
r100=np.corrcoef(all_mats[0.0][0],all_mats[0.0][99])[0,1]
print(f"  信号: pk={X_full.max():.0f}dBm | 漂移: r(1,25)={r25:.3f} r(1,75)={r75:.3f} r(1,100)={r100:.3f}")

# 预处理
X_ds = X_full[:, ::4]
scaler = StandardScaler().fit(X_ds)

# ============ 组切分（分层确保泛化） ============
n_pos = len(all_disps); n_scans = 100
groups = np.repeat(np.arange(n_pos), n_scans)
gids = np.arange(n_pos)
np.random.seed(42)

# 按位移分三档，每档各取 15% 测试
ranges = [(0, 0.16), (0.17, 0.33), (0.34, 0.50)]
test_groups = []
for lo, hi in ranges:
    cand = [g for g in gids if lo <= all_disps[g] <= hi]
    n_t = max(2, int(0.15 * len(cand)))
    test_groups.extend(np.random.choice(cand, n_t, replace=False).tolist())
test_groups = list(set(test_groups))

remain = [g for g in gids if g not in test_groups]
n_val = max(3, int(0.15 * len(remain)))
val_groups = list(np.random.choice(remain, n_val, replace=False))
tr_groups = [g for g in remain if g not in val_groups]

tr_mask = np.isin(groups, tr_groups)
va_mask = np.isin(groups, val_groups)
te_mask = np.isin(groups, test_groups)

print(f"  切分: Tr={tr_mask.sum()}({len(tr_groups)}组) Va={va_mask.sum()}({len(val_groups)}组) Te={te_mask.sum()}({len(test_groups)}组)")
print(f"  测试位移: {sorted([all_disps[g] for g in test_groups])}")

def run_one(label, slice_n):
    """slice_n=None → 全100次, slice_n=15 → 前15次"""
    print(f"\n  [{label}]", flush=True, end=' ')
    X_s, y_s = [], []
    for d in all_disps:
        mat = all_mats[d][:slice_n] if slice_n else all_mats[d]
        for s in mat: X_s.append(s); y_s.append(d)
    X_s=np.array(X_s); y_s=np.array(y_s)
    Xs = scaler.transform(X_s[:, ::4])
    ns = slice_n or 100
    gs = np.repeat(np.arange(n_pos), ns)
    tr=gs[np.isin(gs, tr_groups)]; tr_idx = np.where(np.isin(gs, tr_groups))[0]
    va_idx = np.where(np.isin(gs, val_groups))[0]
    te_idx = np.where(np.isin(gs, test_groups))[0]

    X_tr, y_tr = Xs[tr_idx], y_s[tr_idx]
    X_va, y_va = Xs[va_idx], y_s[va_idx]
    X_te, y_te = Xs[te_idx], y_s[te_idx]
    print(f"n={len(y_s)} Tr={len(y_tr)} Va={len(y_va)} Te={len(y_te)}", flush=True)

    def _train(model, epochs=100):
        m=model.to(device)
        Xt=torch.tensor(X_tr,dtype=torch.float32).unsqueeze(1)
        yt=torch.tensor(y_tr,dtype=torch.float32).view(-1,1)
        Xv=torch.tensor(X_va,dtype=torch.float32).unsqueeze(1)
        yv=torch.tensor(y_va,dtype=torch.float32).view(-1,1)
        Xe=torch.tensor(X_te,dtype=torch.float32).unsqueeze(1)
        ye=torch.tensor(y_te,dtype=torch.float32).view(-1,1)
        # 完整集太大，用 DataLoader 分块推理
        def _predict(model, X):
            model.eval(); preds=[]
            with torch.no_grad():
                for i in range(0,len(X),512):
                    preds.append(model(X[i:i+512].to(device)).cpu())
            return torch.cat(preds).numpy().flatten()

        opt=optim.Adam(m.parameters(),lr=0.001,weight_decay=1e-5)
        sch=optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=1e-5)
        bs = 64 if 'LSTM' in str(type(model)) else 128
        dl=DataLoader(TensorDataset(Xt,yt),batch_size=bs,shuffle=True)
        vd=DataLoader(TensorDataset(Xv,yv),batch_size=512)
        best_vl=float('inf'); best_st=None
        for ep in range(epochs):
            m.train()
            for xb,yb in dl:
                opt.zero_grad(); nn.MSELoss()(m(xb.to(device)),yb.to(device)).backward(); opt.step()
            sch.step(); m.eval(); vl=0
            with torch.no_grad():
                for xb,yb in vd: vl+=nn.MSELoss()(m(xb.to(device)),yb.to(device)).item()*xb.size(0)
            vl/=len(vd.dataset)
            if vl<best_vl: best_vl=vl; best_st={k:v.cpu().clone() for k,v in m.state_dict().items()}
        m.load_state_dict(best_st); m.eval()
        return _predict(m,Xt), _predict(m,Xv), _predict(m,Xe)

    res = {}
    models = [('ResCNN-Std', ResCNN(base=16)),
              ('ResCNN-Lite', ResCNN(base=8, blocks=[1,1,1], dr=(0.5,0.4))),
              ('CNN', CNN1D()), ('CNN+LSTM', CNNLSTM()), ('BiLSTM', BiLSTM())]
    for name, mdl in models:
        t1=time.time(); p_tr,p_va,p_te=_train(mdl)
        res[name]=(p_tr,p_va,p_te)
        print(f"    {name:<14} RMSE={np.sqrt(mean_squared_error(y_te,p_te))*1000:6.1f}um ({time.time()-t1:.0f}s)", flush=True)

    # SVM
    t1=time.time(); n_svm=min(len(y_tr),2500)
    idx=np.random.choice(len(y_tr),n_svm,replace=False) if len(y_tr)>2500 else np.arange(len(y_tr))
    svm=SVR(kernel='rbf',C=10,gamma='scale',epsilon=0.001); svm.fit(X_tr[idx],y_tr[idx])
    res['SVM']=(svm.predict(X_tr),svm.predict(X_va),svm.predict(X_te))
    print(f"    SVM            RMSE={np.sqrt(mean_squared_error(y_te,res['SVM'][2]))*1000:6.1f}um ({time.time()-t1:.0f}s)", flush=True)

    # GB
    t1=time.time()
    gb=GradientBoostingRegressor(n_estimators=150,learning_rate=0.05,max_depth=6,subsample=0.8,min_samples_leaf=5,random_state=42)
    gb.fit(X_tr,y_tr)
    res['GB']=(gb.predict(X_tr),gb.predict(X_va),gb.predict(X_te))
    print(f"    GB             RMSE={np.sqrt(mean_squared_error(y_te,res['GB'][2]))*1000:6.1f}um ({time.time()-t1:.0f}s)", flush=True)

    mets = {}
    for n,(ptr,pva,pte) in res.items():
        mets[n] = {'Tr':{'RMSE':np.sqrt(mean_squared_error(y_tr,ptr))*1000,'R2':r2_score(y_tr,ptr)},
                   'Va':{'RMSE':np.sqrt(mean_squared_error(y_va,pva))*1000,'R2':r2_score(y_va,pva)},
                   'Te':{'RMSE':np.sqrt(mean_squared_error(y_te,pte))*1000,'R2':r2_score(y_te,pte)}}
    return mets, len(y_s), y_te, res

cfg100, n100, y100, res100 = run_one("全100次扫描", None)
cfg15,  n15,  y15,  res15  = run_one("前15次高相关", 15)

# ============ 三线表 ============
order = ['ResCNN-Std','ResCNN-Lite','CNN','CNN+LSTM','BiLSTM','SVM','GB']
print("\n"+"="*125)
print("                                    三  线  表")
print("="*125)
print("  表1  06.20 — 51位点 0~0.50mm — 全100次 vs 前15次高相关(r>0.75) — 测试 RMSE")
print("="*125)
print(f"  {'模型':<16} {'全100-RMSE':>10} {'全100-R2':>8} {'全100-TrR2':>10} | {'前15-RMSE':>10} {'前15-R2':>8} {'前15-TrR2':>10}")
print("─"*125)
bf = min(cfg100[n]['Te']['RMSE'] for n in order)
b15 = min(cfg15[n]['Te']['RMSE'] for n in order)
for n in order:
    r1=cfg100[n]; r2=cfg15[n]
    print(f"  {'★' if r1['Te']['RMSE']==bf else ' '}{n:<15} {r1['Te']['RMSE']:>10.1f} {r1['Te']['R2']:>8.4f} {r1['Tr']['R2']:>10.4f} | "
          f"{'★' if r2['Te']['RMSE']==b15 else ' '}{r2['Te']['RMSE']:>10.1f} {r2['Te']['R2']:>8.4f} {r2['Tr']['R2']:>10.4f}")
print("─"*125)

print(f"\n  前15vs全100差异:")
for n in order:
    r15=cfg15[n]['Te']['RMSE']; r100=cfg100[n]['Te']['RMSE']
    d=(r100-r15)/r100*100 if r100>0 else 0
    print(f"  {n:<16} 全100={r100:>5.0f}um  前15={r15:>5.0f}um  ({d:+5.0f}%)")

# 锐评
print(f"\n{'='*60}")
print(f"  【锐评】")
print(f"{'='*60}")
best_name=[n for n in order if cfg100[n]['Te']['RMSE']==bf][0]
print(f"  冠军: {best_name}  RMSE={bf:.1f} um | 范围 500um → 相对{bf/500*100:.1f}%")
if bf/500 < 0.05:
    print(f"  → 优秀 | DL 在 500um 范围内达到 <5% 相对误差")
elif bf/500 < 0.15:
    print(f"  → 可接受 | Sagnac 无响应限制，需 FP 快条纹补偿")
else:
    print(f"  → 偏弱 | 建议: 1)提升信号至-35dBm 2)增加采样密度")
print("═"*60)

# ============ 可视化 ============
fig=plt.figure(figsize=(20,11))
gs=fig.add_gridspec(2,3,hspace=0.35,wspace=0.3)
colors=['#d62728','#e377c2','#ff7f0e','#2ca02c','#9467bd','#1f77b4','#8c564b']

# 1. RMSE bar
ax=fig.add_subplot(gs[0,0]); x=np.arange(len(order)); w=0.35
ax.bar(x-w/2,[cfg100[n]['Te']['RMSE'] for n in order],w,label='全100次',color='#d62728',alpha=0.85)
ax.bar(x+w/2,[cfg15[n]['Te']['RMSE'] for n in order],w,label='前15次',color='#2ca02c',alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(order,rotation=15,fontsize=8)
ax.set_ylabel('RMSE(um)'); ax.legend(fontsize=8); ax.grid(alpha=0.3,axis='y')
ax.set_title('测试RMSE: 全100次 vs 前15次',fontsize=11,fontweight='bold')

# 2. R2 bar
ax=fig.add_subplot(gs[0,1])
ax.bar(x-w/2,[cfg100[n]['Te']['R2'] for n in order],w,label='全100次',color='#d62728',alpha=0.85)
ax.bar(x+w/2,[cfg15[n]['Te']['R2'] for n in order],w,label='前15次',color='#2ca02c',alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(order,rotation=15,fontsize=8)
ax.set_ylim(0,1.05); ax.legend(fontsize=8); ax.grid(alpha=0.3,axis='y')
ax.set_title('测试R2',fontsize=11,fontweight='bold')

# 3. 泛化诊断
ax=fig.add_subplot(gs[0,2])
for cfg,lb,c in [(cfg100,'全100次','#d62728'),(cfg15,'前15次','#2ca02c')]:
    ax.scatter([cfg[n]['Tr']['R2'] for n in order],[cfg[n]['Te']['R2'] for n in order],s=60,c=c,label=lb)
ax.plot([0.5,1],[0.5,1],'k--',alpha=0.3)
ax.set_xlabel('训练R2'); ax.set_ylabel('测试R2'); ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.set_title('泛化能力',fontsize=11,fontweight='bold')

# 4. 预测vs真实 (ResCNN-Std 全100)
ax=fig.add_subplot(gs[1,:2])
p_te=res100['ResCNN-Std'][2]
ax.scatter(y100*1000,p_te*1000,s=3,alpha=0.3,color='#1f77b4')
ax.plot([0,500],[0,500],'k--',lw=1,alpha=0.5)
ax.set_xlabel('真实位移(um)'); ax.set_ylabel('预测位移(um)')
ax.set_title(f'ResCNN 预测vs真实 | RMSE={cfg100["ResCNN-Std"]["Te"]["RMSE"]:.0f}um',fontsize=11,fontweight='bold')
ax.grid(alpha=0.3)

# 5. 位点MAE分布
ax=fig.add_subplot(gs[1,2])
te_d=sorted(set(y100))
maes=[np.mean(np.abs(p_te[y100==d]-d))*1000 for d in te_d]
ax.bar(range(len(te_d)),maes,color='#1f77b4',alpha=0.85)
ax.axhline(np.mean(maes),color='#d62728',ls='--',lw=1,label=f'均值={np.mean(maes):.0f}um')
ax.set_xlabel('测试位移索引'); ax.set_ylabel('MAE(um)'); ax.legend(fontsize=8); ax.grid(alpha=0.3,axis='y')
ax.set_title('各位移MAE分布',fontsize=11,fontweight='bold')

fig.suptitle('06.20 Sagnac+FP 51位点×100次 — 7模型对比 + 锐评',fontsize=14,fontweight='bold',y=1.01)
fig.savefig(os.path.join(OUT,"model_comparison.png"),dpi=200,bbox_inches='tight')
print(f"\n已保存: model_comparison.png")

# CSV
with open(os.path.join(OUT,"model_comparison.csv"),'w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f)
    w.writerow(['模型','全100-样本','全100-TrRMSE','全100-TeRMSE','全100-TeR2',
                '前15-样本','前15-TrRMSE','前15-TeRMSE','前15-TeR2'])
    for n in order:
        w.writerow([n,n100,f"{cfg100[n]['Tr']['RMSE']:.1f}",f"{cfg100[n]['Te']['RMSE']:.1f}",f"{cfg100[n]['Te']['R2']:.4f}",
                    n15,f"{cfg15[n]['Tr']['RMSE']:.1f}",f"{cfg15[n]['Te']['RMSE']:.1f}",f"{cfg15[n]['Te']['R2']:.4f}"])
print(f"已保存: model_comparison.csv")
print(f"\nV8 完成 → {OUT}")

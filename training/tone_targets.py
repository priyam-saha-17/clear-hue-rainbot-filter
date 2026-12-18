import sys,json,numpy as np
sys.path.insert(0,'.')
import evalr
from evalr import P,d
from scoring import _when
A=np.load('./aug.npz'); R=A['R'].astype(float); X=A['X']
S,N=R.shape[:2]
W=[f"{r}{c}" for r in "ABCD" for c in range(1,7)]
ref=np.array(d['plastic_rgb'],float); lref=np.log(ref/255)
liq=d['liquids']
# targets from seed 0
T=np.full((N,24,3),np.nan)
groups={}
for i,p in enumerate(P):
    kind=d['sets'][p['set']]['kind']
    for j,w in enumerate(W):
        if w not in p['liquids'] or w in p.get('anomalies',[]): continue
        lid=p['liquids'][w]
        if kind=='stability':
            if p['set']=='stability_orange' and p['time']>'2026-12-11T01:45': continue
            key=(p['set'],w)
        else:
            key=lid
            if liq.get(lid,{}).get('is_target_recipe') : key=p['set'].split('_')[1]+':reference'
        groups.setdefault(key,[]).append((i,j,p['time']))
for key,lst in groups.items():
    if isinstance(key,str):  # production: within 10 min of its first reading
        t0=min(_when(t) for *_,t in lst); 
        if key.endswith(':reference'):
            sel=[(i,j) for i,j,t in lst if P[i]['liquids'][W[j]].endswith(':reference')]
        else:
            sel=[(i,j) for i,j,t in lst if (_when(t)-t0)/60<=10]
    else: sel=[(i,j) for i,j,t in lst]
    c=np.median([R[0,i,j] for i,j in sel],axis=0)
    for i,j,t in lst: T[i,j]=c
lam=float(sys.argv[1]) if len(sys.argv)>1 else 5.0
def fit_ab(r,t,pl):
    ab=np.zeros(6); 
    for c in range(3):
        v=r[:,c]; tt=t[:,c]; m=~np.isnan(tt)&(v>3)&(v<250)&(tt>3)&(tt<250)
        lv=np.r_[np.log(v[m]/255)-lref[c], pl[c]-lref[c]]; lt=np.r_[np.log(tt[m]/255)-lref[c], 0.0]
        w=np.r_[np.ones(m.sum()), 3.0]
        # minimise sum w (a + b lv - lt)^2 + lam (b-1)^2
        Am=np.c_[np.ones_like(lv),lv]*np.sqrt(w)[:,None]; y=lt*np.sqrt(w)
        Am=np.r_[Am,[[0,np.sqrt(lam)]]]; y=np.r_[y,np.sqrt(lam)]
        a,b=np.linalg.lstsq(Am,y,rcond=None)[0]; ab[c]=a; ab[3+c]=b
    return ab
AB=np.zeros((S,N,6))
for s in range(S):
    for i in range(N):
        AB[s,i]=fit_ab(R[s,i],T[i],X[s,i,18:21])
np.savez('./ab.npz',AB=AB,T=T)
def apply_ab(r,ab):
    out=np.empty_like(r)
    for c in range(3):
        lv=np.log(np.maximum(r[...,c],1)/255)-lref[c]
        out[...,c]=255*np.exp(lref[c]+ab[...,c,None]+ab[...,3+c,None]*lv)
    return np.clip(out,0,255)
setnames=[p['set'] for p in P]
def ridge(Xtr,Ytr,alpha):
    mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6; Z=(Xtr-mu)/sd
    ym=Ytr.mean(0)
    Wt=np.linalg.solve(Z.T@Z+alpha*np.eye(Z.shape[1]),Z.T@(Ytr-ym))
    return mu,sd,ym,Wt
def pred(m,Xq):
    mu,sd,ym,Wt=m; return ((Xq-mu)/sd)@Wt+ym
alpha=float(sys.argv[2]) if len(sys.argv)>2 else 10.0
feat=lambda X: X  # all
print('oracle (per-frame optimum) seed1:'); evalr.evaluate(apply_ab(R[1],AB[1]))
print('plane only seed1:'); evalr.evaluate(R[1])
# leave-one-set-out, train on seeds 0..6, test seeds 7,8
sets=sorted(set(setnames))
for ts in [7,8]:
    out=np.zeros_like(R[ts])
    for hold in sets:
        tr=np.array([sn!=hold for sn in setnames])
        Xtr=np.concatenate([X[s][tr] for s in range(7)]); Ytr=np.concatenate([AB[s][tr] for s in range(7)])
        m=ridge(Xtr,Ytr,alpha)
        te=~tr; out[te]=apply_ab(R[ts][te],pred(m,X[ts][te]))
    print('LOSO seed',ts); evalr.evaluate(out)
    print('plane only seed',ts); evalr.evaluate(R[ts])
print('=== in-sample sets, held-out seeds')
for alpha in [1,10,100]:
    Xtr=np.concatenate([X[s] for s in range(7)]); Ytr=np.concatenate([AB[s] for s in range(7)])
    m=ridge(Xtr,Ytr,alpha)
    for ts in [7,8]:
        print('alpha',alpha,'seed',ts,end=' '); evalr.evaluate(apply_ab(R[ts],pred(m,X[ts])))

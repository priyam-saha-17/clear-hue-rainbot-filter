import sys,numpy as np
src=open('./fit2.py').read().split("print('oracle")[0]
src=src.replace("A=np.load('./aug.npz'); R=A['R'].astype(float); X=A['X']",
 "A=np.load('./aug.npz'); B=np.load('./aug2.npz'); R=np.concatenate([A['R'],B['R']]).astype(float); X=np.concatenate([A['X'],B['X']])")
src=src.replace("lam=float(sys.argv[1]) if len(sys.argv)>1 else 5.0","lam=5.0")
exec(src)
np.savez('./ab_all.npz',AB=AB)
tr=range(0,20); te=[20,21,22,23]
Xtr=np.concatenate([X[s] for s in tr]); Ytr=np.concatenate([AB[s] for s in tr])
m=ridge(Xtr,Ytr,10.0)
def rep(name,predf):
    sc=[]
    for s in te:
        P_=predf(X[s]); sc.append(evalr.evaluate(apply_ab(R[s],P_),verbose=False))
        bm=np.corrcoef(P_[:,3:].ravel(),AB[s][:,3:].ravel())[0,1]
    print(name,'mean score(no flags) %.3f'%np.mean(sc),'b corr %.2f'%bm)
rep('plane only',lambda x: np.tile([0,0,0,1,1,1],(len(x),1)).astype(float))
rep('oracle',None) if False else None
sc=[evalr.evaluate(apply_ab(R[s],AB[s]),verbose=False) for s in te]; print('oracle %.3f'%np.mean(sc))
rep('ridge',lambda x: pred(m,x))
from sklearn.ensemble import HistGradientBoostingRegressor
ms=[HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=40).fit(Xtr,Ytr[:,k]) for k in range(6)]
import pickle; pickle.dump(ms,open('./gbr.pkl','wb'))
rep('gbr',lambda x: np.stack([mm.predict(x) for mm in ms],1))
print('=== leave-one-set-out (GBR), seeds 20-23')
sets=sorted(set(setnames)); sn=np.array(setnames)
outs={s:np.zeros_like(R[s]) for s in te}
for hold in sets:
    trm=sn!=hold
    Xh=np.concatenate([X[s][trm] for s in tr]); Yh=np.concatenate([AB[s][trm] for s in tr])
    mh=[HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=40).fit(Xh,Yh[:,k]) for k in range(6)]
    for s in te:
        pp=np.stack([mm.predict(X[s][~trm]) for mm in mh],1); outs[s][~trm]=apply_ab(R[s][~trm],pp)
for s in te[:2]: evalr.evaluate(outs[s])
for s in te[:2]: print('plane',end=' '); evalr.evaluate(R[s])

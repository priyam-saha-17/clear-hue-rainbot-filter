import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from skl2onnx import to_onnx
A=np.load('./aug.npz'); B=np.load('./aug2.npz')
X=np.concatenate([A['X'],B['X']]); AB=np.load('./ab_all.npz')['AB']
Xtr=X.reshape(-1,X.shape[-1]).astype(np.float32); Ytr=AB.reshape(-1,6)
P0=dict(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=40)
rng=np.random.default_rng(0)
for b in range(5):
    idx=rng.choice(len(Xtr),int(0.7*len(Xtr)),replace=False)
    for k in range(6):
        m=HistGradientBoostingRegressor(**P0,random_state=b).fit(Xtr[idx],Ytr[idx,k])
        open(f'../tone_b{b}_{k}.onnx','wb').write(to_onnx(m,Xtr[:2],target_opset=17).SerializeToString())
print('ok')

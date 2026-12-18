import numpy as np, pickle
from sklearn.ensemble import HistGradientBoostingRegressor
from skl2onnx import to_onnx
import onnx
A=np.load('./aug.npz'); B=np.load('./aug2.npz')
X=np.concatenate([A['X'],B['X']]); AB=np.load('./ab_all.npz')['AB']
Xtr=X.reshape(-1,X.shape[-1]).astype(np.float32); Ytr=AB.reshape(-1,6)
for k in range(6):
    m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=40).fit(Xtr,Ytr[:,k])
    on=to_onnx(m,Xtr[:2],target_opset=17)
    open(f'../tone{k}.onnx','wb').write(on.SerializeToString())
print('ok')

# Paths: set CHALLENGE_REPO to your clone of SDL-Filter-Challenge (needs its scoring.py and data/).
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
tr=np.load('./tr.npz'); te=np.load('./te.npz')
m=HistGradientBoostingClassifier(max_iter=300,learning_rate=0.08,max_leaf_nodes=31,l2_regularization=1.0)
m.fit(tr['F'],tr['y'])
p=m.predict_proba(te['F'])[:,1]; y=te['y']
w=np.where(y,1.0,2.07)  # emulate 6% rate
for t in [0.3,0.4,0.5,0.6,0.7,0.8]:
    pr=p>t; tp=(w*(pr&y)).sum(); fp=(w*(pr&~y)).sum(); fn=(w*(~pr&y)).sum()
    print(t, 'P',round(tp/(tp+fp),3),'R',round(tp/(tp+fn),3),'F1',round(2*tp/(2*tp+fp+fn),3))
# errors by filled/empty
pr=p>0.5
for f in [True,False]:
    s=te['filled']==f; print('filled' if f else 'empty','miss',(~pr&y&s).sum(),'/',(y&s).sum(),'fp',(pr&~y&s).sum(),'/',(~y&s).sum())
import pickle; pickle.dump(m,open('./gbm.pkl','wb'))

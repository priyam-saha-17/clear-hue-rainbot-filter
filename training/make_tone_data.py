# For each photo x augmentation seed: plane-corrected well readings + context features
import sys, json, numpy as np, importlib.util
sys.path.insert(0,'../SDL-Filter-Challenge')
from scoring import new_light, read_wells, info_for, WELLS
from multiprocessing import Pool
d=json.load(open('../SDL-Filter-Challenge/data/index.json')); P=d['photos']
spec=importlib.util.spec_from_file_location('f','../filter.py'); f=importlib.util.module_from_spec(spec); sys.path.insert(0,'..'); spec.loader.exec_module(f)
imgs=None
def ctx(img, info):
    """context features of a (plane-corrected) image: log percentiles of the plate region per channel"""
    ws=np.array(list(info['wells'].values())); x0,y0=ws.min(0)-60; x1,y1=ws.max(0)+60
    reg=img[max(0,y0):y1:4, max(0,x0):x1:4].reshape(-1,3).astype(np.float32)
    q=np.percentile(reg,[2,10,25,50,75,90],axis=0)  # 6x3
    return np.log(np.maximum(q,1)/255.0).ravel()
def job(a):
    i,seed=a
    global imgs
    if imgs is None: imgs=np.load('./imgs.npy',mmap_mode='r')
    p=P[i]; im=np.asarray(imgs[i])
    if seed>0: im=new_light(im,np.random.default_rng([seed]+[ord(c) for c in p['id']]))
    info=info_for(p,d['plastic_rgb'])
    coef,c,s=f.plastic_field(im,info)
    out=f.apply_field(im,coef,c,s)
    r=read_wells(out,{w:tuple(p['wells'][w]) for w in WELLS},p['radius'])
    pts=f.plastic_points(p['wells']).astype(int)
    pv=np.median([np.median(out[y-3:y+4,x-3:x+4].reshape(-1,3),0) for x,y in pts],0)
    return np.array([r[w] for w in WELLS]), np.r_[ctx(out,info), np.log(np.maximum(pv,1)/255.0), coef.ravel()]
if __name__=='__main__':
    seeds=list(range(int(sys.argv[1].split(':')[0]),int(sys.argv[1].split(':')[1])))
    with Pool(4) as pool: res=pool.map(job,[(i,s) for s in seeds for i in range(len(P))],chunksize=4)
    R=np.array([r[0] for r in res]).reshape(len(seeds),len(P),24,3); X=np.array([r[1] for r in res]).reshape(len(seeds),len(P),-1)
    np.savez(sys.argv[2] if len(sys.argv)>2 else './aug.npz',R=R,X=X); print(R.shape,X.shape)

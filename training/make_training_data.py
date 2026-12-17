# Paths: set CHALLENGE_REPO to your clone of SDL-Filter-Challenge (needs its scoring.py and data/).
import os, sys, json, numpy as np, time
sys.path.insert(0,os.environ.get('CHALLENGE_REPO','../SDL-Filter-Challenge')); sys.path.insert(0,'..')
from scoring import new_light, add_anomalies, WELLS
from wellfeat import features
from PIL import Image
from multiprocessing import Pool
d=json.load(open(os.environ.get('CHALLENGE_REPO','../SDL-Filter-Challenge')+'/data/index.json'))
photos=d['photos']; plastic=np.array(d['plastic_rgb'])
def plastic_now(image, wells):
    spots = []
    for row, below in zip("ABC", "BCD"):
        for col in range(1, 6):
            x, y = np.mean([wells[r + str(c)] for r in (row, below) for c in (col, col + 1)], axis=0).astype(int)
            spots.append(image[y - 3:y + 4, x - 3:x + 4].reshape(-1, 3))
    return np.median(np.concatenate(spots), axis=0)
def job(args):
    i, seed = args
    p=photos[i]
    img=np.asarray(Image.open(os.environ.get('CHALLENGE_REPO','../SDL-Filter-Challenge')+'/data/'+p['file']).convert('RGB'))
    wells={w:tuple(p['wells'][w]) for w in WELLS}
    rng=np.random.default_rng([seed,i])
    img=new_light(img,rng)
    img,hit=add_anomalies(img,wells,p['radius'],np.random.default_rng([seed,i,7]),rate=0.12)
    hit|=set(p.get('anomalies',[]))
    gain=plastic/np.maximum(plastic_now(img,wells),1)
    F=features(img,wells,p['radius'],gain)
    y=np.array([w in hit for w in WELLS])
    filled=np.array([w in p['liquids'] for w in WELLS])
    return F,y,filled,np.full(24,i)
if __name__=='__main__':
    seeds=[int(s) for s in sys.argv[1].split(',')]
    t=time.time()
    with Pool(4) as pool:
        res=pool.map(job,[(i,s) for s in seeds for i in range(len(photos))])
    F=np.concatenate([r[0] for r in res]);y=np.concatenate([r[1] for r in res]);fi=np.concatenate([r[2] for r in res]);pi=np.concatenate([r[3] for r in res])
    np.savez(sys.argv[2],F=F,y=y,filled=fi,photo=pi)
    print(F.shape,y.mean(),time.time()-t)

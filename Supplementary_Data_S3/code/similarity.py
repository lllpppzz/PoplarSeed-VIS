"""Label-blind screen of foreground appearance. Groups are image proxies, not physical seed or frame IDs."""
import sys
import pandas as pd
import numpy as np
from scipy.sparse.csgraph import connected_components
from PIL import Image
import cv2
from joblib import Parallel,delayed
from common import S1,OUT,save,inputs,scores
from cross import build

def similarity(m):
    gray=[]
    for r in m.itertuples(index=False):
        with Image.open(S1/r.image_path) as img:
            v=np.asarray(img.convert('RGB')).astype('float32')-128
        with Image.open(S1/r.mask_path) as fg:
            v[np.asarray(fg)==0]=0
        gray.append(cv2.resize(v,(48,48),interpolation=cv2.INTER_AREA).ravel())
    x=np.asarray(gray,dtype=np.float64)
    x=x/np.linalg.norm(x,axis=1)[:,None]
    flip=x.reshape(-1,48,48,3)[:,::-1,::-1].reshape(x.shape)
    sim=np.maximum(x@x.T,x@flip.T)
    np.fill_diagonal(sim,0)
    return sim

def main():
    d,m,g=inputs()
    sim=similarity(m)
    tr=np.flatnonzero(d.split.to_numpy()=='train')
    te=np.flatnonzero(d.split.to_numpy()=='test')
    rows=[];pred=[];cl=[];ctrl=[];pairs=[]
    y=d.variety.to_numpy()
    X=d[g['Combined']].to_numpy()
    def score(a):
        p=build('SVM92').fit(X[a],y[a]).predict(X[te])
        return p,scores(y[te],p)
    p0,s0=score(tr)
    assert s0['correct']==443
    rows.append(dict(threshold=1.0,linked_test=0,excluded_train=0,n_components=len(d),**s0))
    for j,t in enumerate([.995,.99,.98,.97]):
        u,v=np.where(np.triu(sim>=t,1))
        n,cc=connected_components(sim>=t,directed=False)
        pairs.append(pd.DataFrame({'threshold':t,'id_a':d.seed_id.to_numpy()[u],
                                   'id_b':d.seed_id.to_numpy()[v],'cosine':sim[u,v]}))
        cl.append(pd.DataFrame({'threshold':t,'seed_id':d.seed_id,'component':cc}))
        a=tr[~np.isin(cc[tr],cc[te])]
        assert set(cc[a]).isdisjoint(cc[te]) and sim[a][:,te].max()<t
        linked=np.isin(cc[te],cc[tr])
        p,s=score(a)
        pred.append(pd.DataFrame({'threshold':t,'seed_id':d.seed_id.iloc[te],'source':y[te],
                      'linked':linked,'original':p0,'screened':p}))
        rows.append(dict(threshold=t,linked_test=linked.sum(),excluded_train=len(tr)-len(a),n_components=n,
                         pairs=len(u),max_size=np.bincount(cc).max(),across_harvest=(d.batch.values[u]!=d.batch.values[v]).sum(),
                         original_on_unlinked=(p0[~linked]==y[te][~linked]).mean(),
                         original_on_linked=(p0[linked]==y[te][linked]).mean(),**s))
        # Remove the same number per training harvest by simple random sampling.
        sizes=d.iloc[a].batch.value_counts()
        train_batches=[(b,np.sort(z.index.to_numpy())) for b,z in d.iloc[tr].groupby('batch')]
        def draw(r):
            rng=np.random.default_rng(12000+j*100+r)
            keep=np.sort(np.concatenate([rng.choice(ix,size=int(sizes[b]),replace=False) for b,ix in train_batches]))
            assert len(keep)==len(a) and len(np.intersect1d(keep,te))==0
            return dict(threshold=t,replicate=r,seed=12000+j*100+r,**score(keep)[1])
        ctrl.extend(Parallel(n_jobs=6,backend='threading')(delayed(draw)(r) for r in range(30)))
    save(pd.concat(pairs),'similarity_pairs.csv')
    save(pd.concat(cl),'image_components.csv')
    save(pd.concat(pred),'screen_predictions.csv')
    save(pd.DataFrame(rows),'screen_results.csv')
    save(pd.DataFrame(ctrl),'screen_random_removals.csv')
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(ctrl).groupby('threshold').accuracy.agg(['mean','min','max']))
if __name__=='__main__':main()

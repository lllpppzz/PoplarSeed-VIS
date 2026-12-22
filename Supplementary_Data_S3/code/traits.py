"""Descriptive, per-harvest and model-based checks. Uses all available fixed observations."""
from pathlib import Path
import sys
import json
import csv
import gzip
import collections
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr, chi2
from scipy.optimize import brentq, minimize_scalar
from common import S1, OUT, inputs, save, report, hash_file

sys.path.insert(0,str(S1/'code'))
from phenotype_core import segment_seed
from cluster_analysis import random_intercept_reml

PAIRS=[('width_mm','area_mm2'),('width_mm','circularity'),('v_mean','s_mean'),('v_mean','glcm_entropy_d1')]
TRAITS=['length_mm','width_mm','area_mm2','circularity','s_mean','v_mean','glcm_contrast_d1','glcm_homogeneity_d1','glcm_entropy_d1']
def hue(row):
    ip,mp=S1/row.image_path,S1/row.mask_path
    assert hash_file(ip)==row.image_sha256 and hash_file(mp)==row.mask_sha256
    with Image.open(ip) as im:
        rgb=np.asarray(im.convert('RGB'))
    with Image.open(mp) as raw:
        mask=np.asarray(raw)>0
    regen,_=segment_seed(rgb)
    assert np.array_equal(regen.astype(bool),mask)
    hsv=cv2.cvtColor(rgb.astype(np.float32)/255,cv2.COLOR_RGB2HSV)[mask]
    h=hsv[:,0]; s=hsv[:,1].astype('float64')
    gray=s==0
    assert (h[gray]==0).all() and s.sum()>0
    rec={'seed_id':row.seed_id,'source':row.material,'harvest':row.batch,
         'foreground':len(h),'zero_saturation':int(gray.sum()),'zero_fraction':float(gray.mean())}
    for lab,w in [('original',np.ones_like(s)),('chromatic',(~gray).astype(float)),('weighted',s)]:
        # Use the same float32 hue and float32 20-degree bin edges as in S1.
        v=np.histogram(h,bins=18,range=(0,360),weights=w)[0]
        assert np.isclose(v.sum(),w.sum())
        v/=v.sum()
        for i,r in enumerate(v):rec[f'{lab}_{i:02}']=r
        mean=np.average(np.exp(1j*np.deg2rad(h.astype(float))),weights=w)
        rec[lab+'_mean_deg']=float(np.angle(mean,deg=True)%360)
    return rec

def hue_checks(m,d):
    with ThreadPoolExecutor(max_workers=6) as ex:
        h=pd.DataFrame(ex.map(hue,m.itertuples(index=False)))
    for i in range(18):
        assert np.allclose(h[f'original_{i:02}'],d[f'h_hist_{i:02}'],atol=1e-12,rtol=0)
    save(h,'hue_by_seed.csv.gz')
    rows=[]
    for group in ('source','harvest'):
        for name,x in h.groupby(group):
            for mode in ('original','chromatic','weighted'):
                rec={'level':group,'name':name,'n':len(x),'mode':mode,
                     'gray_fraction_per_seed':x.zero_fraction.mean()}
                freqs=x[[f'{mode}_{i:02}' for i in range(18)]].mean().to_numpy()
                rec.update({f'h{i*20}_{(i+1)*20}':p for i,p in enumerate(freqs)})
                rec.update(peak_lower_deg=int(freqs.argmax())*20,contrast_pp=100*(freqs[2]-freqs[1]))
                rows.append(rec)
    tab=pd.DataFrame(rows)
    save(tab,'hue_summary.csv')
    print(tab[(tab.level=='source')|(tab.name.str.contains('HENAN'))][['name','mode','h20_40','h40_60','peak_lower_deg']].round(5))
    report({'gray_pixels':int(h.zero_saturation.sum()),'foreground_pixels':int(h.foreground.sum()),
            'zero_saturation_fraction':float(h.zero_saturation.sum()/h.foreground.sum()),
            'all_achromatic_images':0,'reproduced_masks':len(h)},'hue_check.json')

def associations(d):
    rows=[]
    for a,b in PAIRS:
        for key,s in [('Pooled',d),*d.groupby('batch')]:
            rows.append({'x':a,'y':b,'harvest':key,'source':s.variety.iloc[0] if key!='Pooled' else 'Pooled',
                         'n':len(s),'rho':spearmanr(s[a],s[b]).statistic})
    df=pd.DataFrame(rows)
    assert df.rho.notna().all()
    save(df,'spearman_by_harvest.csv')
    out=[]
    for (a,b),sub in df.groupby(['x','y'],sort=False):
        pooled=sub.iloc[0].rho
        v=sub.iloc[1:].rho
        equal=sub.iloc[1:].groupby('source').rho.median().median()
        out.append(dict(x=a,y=b,pooled=pooled,median=v.median(),q25=v.quantile(.25),q75=v.quantile(.75),
                        minimum=v.min(),maximum=v.max(),same_sign=int((v*pooled>0).sum()),median_of_source_medians=equal))
    s=pd.DataFrame(out)
    assert np.allclose(s.pooled.round(3),[.877,.858,-.808,-.821])
    save(s,'spearman_summary.csv')
    print(s.to_string(index=False))

def reml_setup(d,trait):
    groups=d.groupby(['variety','batch'])[trait].agg(['size','mean','var']).reset_index()
    n=groups['size'].to_numpy(float)
    x=groups['mean'].to_numpy()
    s=np.sum((n-1)*groups['var'].to_numpy())
    g=pd.Categorical(groups.variety).codes.astype(int)
    k=int(g.max()+1)
    N=int(n.sum())
    def profile(lam,means=x,rss=s):
        den=1+n*lam
        w=n/den
        totals=np.bincount(g,weights=w,minlength=k)
        beta=np.bincount(g,weights=w*means,minlength=k)/totals
        v=(rss+np.sum(w*(means-beta[g])**2))/(N-k)
        return 0.5*((N-k)*np.log(v)+np.log(den).sum()+np.log(totals).sum()),v,beta
    return n,g,x,s,profile

def icc(d):
    # Profile the restricted likelihood; use an independent exact-statistic parametric bootstrap.
    s=d[d.groupby('variety').batch.transform('nunique')>1].copy()
    assert len(s)==1937 and s.batch.nunique()==10
    boot=[];rows=[];sensitivity=[]
    for j,t in enumerate(TRAITS):
        n,g,x,w,profile=reml_setup(s,t)
        base=random_intercept_reml(s,t)
        lam=base['variance_ratio']; opt,sig,beta=profile(lam)
        assert np.isclose(sig,base['seed_residual_variance'])
        def dev(val):return 2*(profile(val)[0]-opt)-chi2.ppf(.95,1)
        lo=0. if dev(0)<=0 else brentq(dev,0,lam)
        hi=brentq(dev,lam,max(lam*5000,1e4))
        # Conditional on the estimated fixed means, simulate the exact joint law of batch
        # means and pooled within-batch SSE under the Gaussian random-intercept model.
        rng=np.random.default_rng(4776384+j)
        B=5000
        u=rng.normal(size=(B,len(n)))*np.sqrt(sig*lam)
        e=rng.normal(size=u.shape)*np.sqrt(sig/n)
        means=beta[g]+u+e
        ss=sig*rng.chisquare(int(n.sum()-len(n)),size=B)
        good=[]
        for r in range(B):
            f=lambda z:profile(z,means[r],ss[r])[0]
            sol=minimize_scalar(lambda a:f(np.exp(a)),bounds=(-18,18),method='bounded',options={'xatol':1e-8})
            if not sol.success or not np.isfinite(sol.fun):
                raise ArithmeticError((t,r,sol))
            lv=0 if f(0)<=sol.fun+1e-8 else np.exp(sol.x)
            good.append(lv/(1+lv))
        boot.append(pd.Series(good,name=t))
        low,high=np.percentile(good,[2.5,97.5])
        rows.append({'trait':t,'ICC':base['batch_icc'],'boot_low':low,'boot_high':high,
                     'profile_low':lo/(1+lo),'profile_high':hi/(1+hi),'replicates':B,
                     'zero_boundary':good.count(0),'bootstrap_seed':4776384+j})
        for name in sorted(s.variety.unique()):
            drop=s[s.variety!=name]
            sensitivity.append({'trait':t,'omitted_source':name,'n':len(drop),'harvests':drop.batch.nunique(),
                                'ICC':random_intercept_reml(drop,t)['batch_icc']})
        print(t,rows[-1],flush=True)
    save(pd.DataFrame(rows),'icc_intervals.csv')
    save(pd.concat(boot,axis=1).assign(draw=np.arange(1,5001)),'icc_simulation.csv.gz')
    save(pd.DataFrame(sensitivity),'icc_leave_source_out.csv')

def qz(d):
    old=pd.read_csv(S1/'data/batch_context_predictions.csv.gz')
    source='SHANXI QZ'
    names=['SHANXI QZ','SHANXI XY','NJFU 895','HENAN ZL']
    q=old.loc[(old.validation=='Unseen batch')&(old.variety==source)].copy()
    assert not q.duplicated(['split','model','seed_id']).any()
    counts=q.groupby(['model','batch','split','prediction']).size().unstack(fill_value=0)[names]
    prop=counts.div(counts.sum(axis=1),axis=0)
    assert (prop.groupby(level=[0,1]).size()==16).all()
    save(prop.reset_index(),'qz_destinations_by_split.csv')
    summary=prop.groupby(level=[0,1]).agg(['mean','min','max'])
    summary.columns=['_'.join(x) for x in summary.columns]
    save(summary.reset_index(),'qz_destination_summary.csv')
    sel=q[q.model=='Combined']
    assert sel.groupby('seed_id').size().eq(16).all()
    ps=sel.groupby(['batch','seed_id','prediction']).size().unstack(fill_value=0)[names]/16.
    freq=ps.reset_index().merge(d,on=['batch','seed_id'],validate='one_to_one')
    traits=['aspect_ratio','circularity','area_mm2','s_mean','v_mean','glcm_entropy_d1']
    save(freq[['batch','seed_id']+names+traits],'qz_seed_frequencies.csv')
    # Compare predicted-XY frequencies with the six traits within each held-out QZ harvest.
    rows=[];dist=[]
    for b,v in freq.groupby('batch'):
        for t in traits:
            rows.append(dict(harvest=b,trait=t,n=len(v),rho_xy=spearmanr(v[t],v['SHANXI XY']).statistic,
                             rho_correct=spearmanr(v[t],v['SHANXI QZ']).statistic))
        for split in sorted(sel.loc[sel.batch==b,'split'].unique()):
            batches=old.loc[(old.split==split)&(old.validation=='Unseen batch')&(old.model=='Combined'),'batch'].unique()
            train=d[d.variety.isin(names)&~d.batch.isin(batches)].copy()
            scale=train[traits].std(ddof=0)
            assert set(v.seed_id).isdisjoint(train.seed_id)
            for target in names:
                m=train.loc[train.variety==target,traits].mean()
                delta=(v[traits].mean()-m)/scale
                dist.append(dict(harvest=b,split=split,training_source=target,
                                 rms_standardized_difference=float(np.sqrt((delta**2).mean())),**delta.to_dict()))
    save(pd.DataFrame(rows),'qz_within_harvest.csv')
    save(pd.DataFrame(dist),'qz_training_centroid_differences.csv')
    dm=d.groupby(['variety','batch'])[traits].mean().reset_index()
    save(dm,'harvest_centroids.csv')

if __name__=='__main__':
    D,M,G=inputs()
    hue_checks(M,D)
    associations(D)
    qz(D)
    icc(D)

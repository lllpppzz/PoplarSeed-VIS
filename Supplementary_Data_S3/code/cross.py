"""Locked four-source comparisons, one holdout and one matched random split per configuration."""
from itertools import product
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from common import inputs, S1, OUT, save, report, scores

FORMS=['Whole harvest','Matched random']
MODELS=['SVM92','SVM68','RF92','HGB92','ResNet18-SVM']
def build(which):
    if which=='RF92':
        return RandomForestClassifier(n_estimators=128,max_features='sqrt',min_samples_leaf=1,random_state=42,n_jobs=1)
    if which=='HGB92':
        return HistGradientBoostingClassifier(max_iter=100,learning_rate=.1,max_leaf_nodes=31,
            min_samples_leaf=20,max_bins=64,early_stopping=False,random_state=42)
    return make_pipeline(StandardScaler(),SVC(C=50,gamma='scale',kernel='rbf'))

def fit_one(name,x,rec,classes,split,form,a,b):
    y=rec['outcome']
    ids=rec['ids']
    batch=rec['batch']
    assert not set(ids[a]) & set(ids[b])
    assert len(a)+len(b)==1937
    if form==FORMS[0]:
        assert not (set(batch[a]) & set(batch[b]))
    estimator=build(name)
    estimator.fit(x[a],y[a])
    ans=estimator.predict(x[b])
    gamma=estimator[-1]._gamma if hasattr(estimator,'steps') else None
    result=dict(model=name,validation=form,split=split,train=len(a),gamma=gamma,**scores(y[b],ans))
    p=pd.DataFrame({'split':split,'validation':form,'model':name,'seed_id':ids[b],
                    'harvest':batch[b],'source':classes[y[b]],'prediction':classes[ans]})
    return result,p

def main():
    d,_,g=inputs()
    embedded=np.load(OUT/'resnet18_features.npz')
    assert np.array_equal(d.seed_id,embedded['seed_id'])
    keep=d.groupby('variety').batch.transform('nunique')>1
    s=d.loc[keep].reset_index(drop=True)
    full=s[g['Combined']].to_numpy()
    short=s[g['Without Texture']].to_numpy()
    learned=embedded['features'][keep.to_numpy()].astype('float64')
    xs=dict(zip(MODELS,[full,short,full,full,learned],strict=True))
    y,classnames=pd.factorize(s.variety,sort=True)
    classes=classnames.to_numpy()
    rec=dict(ids=s.seed_id.to_numpy(),batch=s.batch.to_numpy(),outcome=y)
    choices=list(product(*(sorted(s.loc[s.variety==c,'batch'].unique()) for c in classes)))
    assert len(choices)==32
    splits=[]
    for split,choice in enumerate(choices):
        hold=s.batch.isin(choice).to_numpy()
        a,b=np.flatnonzero(~hold),np.flatnonzero(hold)
        rng=np.random.default_rng(42+split)
        c,e=[],[]
        for j in range(4):
            idx=np.flatnonzero(y==j)
            rng.shuffle(idx)
            n=(y[b]==j).sum()
            c.extend(idx[n:])
            e.extend(idx[:n])
        c,e=np.array(c),np.array(e)
        assert np.array_equal(np.bincount(y[e]),np.bincount(y[b]))
        splits.extend([(split,FORMS[0],a,b),(split,FORMS[1],c,e)])
    archived=pd.read_csv(S1/'data/batch_context_predictions.csv.gz')
    old=archived[archived.model.eq('Combined')].copy()
    old['validation']=old.validation.map({'Unseen batch':FORMS[0],'Matched seed split':FORMS[1]})
    for split,form,a,b in splits:
        oo=old[(old.split==split)&(old.validation==form)]
        assert set(oo.seed_id)==set(rec['ids'][b])
    jobs=(delayed(fit_one)(name,x,rec,classes,*parts) for name,x in xs.items() for parts in splits)
    with parallel_config(backend='loky',inner_max_num_threads=1):
        pairs=Parallel(n_jobs=6,batch_size=1,verbose=3,max_nbytes=None)(jobs)
    sc=pd.DataFrame([p[0] for p in pairs])
    pred=pd.concat([p[1] for p in pairs],ignore_index=True)
    keys=['split','validation','seed_id']
    c=old.merge(pred[pred.model.eq('SVM92')],on=keys,suffixes=('_old','_new'),validate='one_to_one')
    assert len(c)==len(old)==49488
    assert (c.prediction_new==c.prediction_old).all() and (c.source==c.variety).all()
    assert pred.groupby(keys).model.nunique().eq(len(MODELS)).all()
    save(pred,'cross_predictions.csv.gz')
    save(sc,'cross_splits.csv')
    cols=['accuracy','macro_f1','balanced_accuracy']
    avg=sc.groupby(['model','validation'])[cols].agg(['mean','std','min','max'])
    avg.columns=['_'.join(x) for x in avg.columns]
    save(avg.reset_index(),'cross_summary.csv')
    diffs=[]
    def paired(a,b,label):
        a=a.set_index('split').sort_index()
        b=b.set_index('split').sort_index()
        assert len(a)==len(b)==32 and a.index.equals(b.index)
        for col in cols:
            x=100*(a[col]-b[col])
            diffs.append(dict(contrast=label,metric=col,mean=x.mean(),median=x.median(),minimum=x.min(),
                              maximum=x.max(),higher=(x>1e-10).sum(),tied=(x.abs()<=1e-10).sum(),lower=(x< -1e-10).sum()))
    for form,f in sc.groupby('validation'):
        paired(f[f.model=='SVM92'],f[f.model=='SVM68'],form+' 92 minus 68')
    for name,f in sc.groupby('model'):
        paired(f[f.validation==FORMS[1]],f[f.validation==FORMS[0]],name+' random minus whole')
    save(pd.DataFrame(diffs),'paired_contrasts_pp.csv')
    held=pred[pred.validation==FORMS[0]].copy()
    held['hit']=(held.prediction==held.source).astype(int)
    within=held.groupby(['model','harvest','split']).hit.mean()
    tab=within.groupby(level=[0,1]).agg(['mean','min','max','size']).reset_index()
    save(tab,'held_recall.csv')
    print(avg[['accuracy_mean','macro_f1_mean','balanced_accuracy_mean']].round(5))
    print(pd.DataFrame(diffs).iloc[:6])
    report({'splits':32,'paired':True,'sources':classes.tolist(),'archived_predictions_reproduced':len(c),
            'models':{name:str(build(name)) for name in MODELS}},'cross_check.json')
if __name__=='__main__':main()

"""Compare three classifier families on the archived PoplarSeed-VIS seven-material split."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path
import json
import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

SEED=42
RF='Random forest'
GB='Histogram gradient boosting'
SVM='RBF SVM'
GROUPS=('Morphology','Color','Texture','Combined')

def candidates(family):
    if family==RF:
        return [dict(n_estimators=128,max_depth=d,max_features=f,min_samples_leaf=l)
                for d,f,l in product((6,10,16,24,None),('sqrt',.5,1.),(1,3))]
    return [dict(max_iter=100,learning_rate=r,max_leaf_nodes=n,min_samples_leaf=l,
                 max_bins=64,early_stopping=False)
            for r,n,l in product((.03,.05,.1,.15,.2),(7,15,31),(10,30))]

def build(family,params):
    if family==RF:return RandomForestClassifier(random_state=SEED,n_jobs=1,**params)
    if family==GB:return HistGradientBoostingClassifier(random_state=SEED,**params)
    return make_pipeline(StandardScaler(),SVC(kernel='rbf',random_state=SEED,**params))

def cv_trial(group,family,ix,params,x,y,fold_ids):
    result={'representation':group,'family':family,'candidate':ix,'params':json.dumps(params,sort_keys=True)}
    scores=[]
    for fold in range(1,6):
        valid=fold_ids==fold
        m=build(family,params).fit(x[~valid],y[~valid])
        score=f1_score(y[valid],m.predict(x[valid]),average='macro')
        result[f'fold_{fold}']=score
        scores.append(score)
    result['mean_validation_macro_f1']=float(np.mean(scores))
    return result

def main(source,out,n_jobs):
    out.mkdir(parents=True,exist_ok=True)
    features=pd.read_csv(source/'data/seed_features.csv')
    groups=json.loads((source/'data/feature_groups.json').read_text('utf-8'))
    train=features.loc[features.split=='train'].reset_index(drop=True)
    test=features.loc[features.split=='test'].reset_index(drop=True)
    folds=pd.read_csv(source/'data/tuning_cv_fold_manifest.csv').set_index('seed_id')
    assert train.seed_id.is_unique and test.seed_id.is_unique and not set(train.seed_id)&set(test.seed_id)
    assert len(train)==1940 and len(test)==486 and set(folds.index)==set(train.seed_id)
    fold_ids=folds.loc[train.seed_id,'selection_validation_fold'].to_numpy()
    assert set(fold_ids)==set(range(1,6))
    assert set(train.batch)==set(test.batch) and len(set(train.batch))==13
    y=train.variety.to_numpy()
    xy={g:train[groups[g]].to_numpy() for g in GROUPS}
    old=pd.read_csv(source/'tables/primary_and_ablation_metrics.csv')
    archived=pd.read_csv(source/'data/primary_predictions.csv')
    tasks=(delayed(cv_trial)(g,f,i,p,xy[g],y,fold_ids) for g in GROUPS for f in (RF,GB)
           for i,p in enumerate(candidates(f)))
    with parallel_config(backend='loky',inner_max_num_threads=1):
        grid=pd.DataFrame(Parallel(n_jobs=n_jobs,max_nbytes=None,verbose=5)(tasks))
    grid.to_csv(out/'tree_training_grid.csv',index=False)
    rows=[];preds=[]
    for g in GROUPS:
        for family in (SVM,RF,GB):
            if family==SVM:
                v=old[(old.setting=='Tuned')&(old.representation==g)].iloc[0]
                params={'C':float(v.C),'gamma':v.gamma_spec if v.gamma_spec=='scale' else float(v.gamma_spec)}
                cv=float(v.selection_cv_macro_f1)
            else:
                sub=grid[(grid.family==family)&(grid.representation==g)]
                assert len(sub)==30
                best=sub.sort_values(['mean_validation_macro_f1','candidate'],ascending=[False,True]).iloc[0]
                params=json.loads(best.params)
                cv=float(best.mean_validation_macro_f1)
            with threadpool_limits(limits=1):
                model=build(family,params).fit(xy[g],y)
                pred=model.predict(test[groups[g]].to_numpy())
            if family==SVM:
                ref=archived[(archived.setting=='Tuned')&(archived.representation==g)].set_index('seed_id')
                assert list(ref.loc[test.seed_id,'prediction'])==list(pred)
            rows.append(dict(representation=g,family=family,features=len(groups[g]),train_n=len(train),
                             test_n=len(test),correct=int(np.sum(pred==test.variety)),test_accuracy=accuracy_score(test.variety,pred),
                             test_macro_f1=f1_score(test.variety,pred,average='macro'),
                             test_balanced_accuracy=balanced_accuracy_score(test.variety,pred),
                             best_cv_macro_f1=cv,params=json.dumps(params,sort_keys=True)))
            preds.append(test[['seed_id','batch','variety']].assign(representation=g,family=family,prediction=pred))
    pd.DataFrame(rows).to_csv(out/'classifier_results.csv',index=False)
    pd.concat(preds,ignore_index=True).to_csv(out/'classifier_predictions.csv',index=False)
    print(pd.DataFrame(rows)[['representation','family','correct','test_accuracy','test_macro_f1']].to_string(index=False))

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('s1',type=Path);ap.add_argument('output',type=Path)
    ap.add_argument('--jobs',type=int,default=4)
    args=ap.parse_args()
    main(args.s1,args.output,args.jobs)

"""Sensitivity to using one image per connected group. These are not confirmed physical-seed identities."""
import sys
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from joblib import Parallel,delayed
from common import inputs, S1, OUT, save, report, scores
from cross import build
from traits import PAIRS, random_intercept_reml
def main():
    d,m,g=inputs()
    comp=pd.read_csv(OUT/'image_components.csv')
    y=d.variety.to_numpy()
    x=d[g['Combined']].to_numpy()
    stats=[]
    cross=[]
    pred=[]
    for threshold in (.995,.99,.98):
        records=comp[comp.threshold==threshold].set_index('seed_id').loc[d.seed_id].reset_index()
        assert records.groupby('component').seed_id.size().sum()==2426
        assert d.groupby(records.component).batch.nunique().max()==1
        choose=records.sort_values('seed_id').drop_duplicates('component').index
        temp=d.loc[sorted(choose)].copy()
        v=temp[temp.groupby('variety').batch.transform('nunique')>1]
        row={'threshold':threshold,'n':len(temp),'four_source_n':len(v)}
        for t in ['length_mm','area_mm2']:
            row[t+'_icc']=random_intercept_reml(v,t)['batch_icc']
        for a,b in PAIRS:
            row[a+'_'+b]=spearmanr(temp[a],temp[b]).statistic
        stats.append(row)
        arch=pd.read_csv(S1/'tables/batch_validation_reproduced.csv')
        arch=arch[(arch.model=='Combined')&(arch.validation=='Unseen batch')]
        def fit(i,choice):
            hold=v.batch.isin(choice.split('|'))
            a=v.index[~hold];b=v.index[hold]
            assert set(v.variety.unique())==set(y[a])==set(y[b])
            assert not set(records.component.iloc[a])&set(records.component.iloc[b])
            q=build('SVM92').fit(x[a],y[a]).predict(x[b])
            return dict(threshold=threshold,split=i,**scores(y[b],q)),pd.DataFrame({
                'threshold':threshold,'split':i,'seed_id':v.loc[b].seed_id,'source':y[b],'prediction':q})
        results=Parallel(n_jobs=5,backend='threading')(delayed(fit)(a.split,a.held_batches) for a in arch.itertuples())
        cross.extend(k for k,p in results)
        pred.extend(p for k,p in results)
    save(pd.DataFrame(stats),'component_sensitivity.csv')
    save(pd.DataFrame(cross),'component_whole_harvest.csv')
    save(pd.concat(pred),'component_predictions.csv.gz')
    print(pd.DataFrame(stats).round(4).to_string(index=False))
    print(pd.DataFrame(cross).groupby('threshold')[['accuracy','macro_f1']].mean())
if __name__=='__main__':main()

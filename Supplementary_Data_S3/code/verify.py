"""Recompute displayed scores from the individual predictions and check the splits."""
import json
import numpy as np
import pandas as pd
from common import S1, OUT,inputs, report

d,m,g=inputs()
read=lambda x:pd.read_csv(OUT/x)
cross=read('cross_predictions.csv.gz')
checks=read('cross_splits.csv').set_index(['model','split','validation'])
keys=m.set_index('seed_id')
assert len(cross)==247440 and len(checks)==320
archived=pd.read_csv(S1/'data/batch_context_predictions.csv.gz')
old=archived[archived.model=='Combined'].copy()
old['validation']=old.validation.map({'Unseen batch':'Whole harvest','Matched seed split':'Matched random'})
holdouts={(k,form):set(f.seed_id) for (k,form),f in old.groupby(['split','validation'])}
def validate(group,expected):
    assert group.seed_id.is_unique
    assert np.array_equal(keys.loc[group.seed_id,'material'].to_numpy(),group.source.to_numpy())
    labs=sorted(group.source.unique())
    c=pd.crosstab(group.source,group.prediction).reindex(index=labs,columns=labs,fill_value=0).to_numpy()
    assert c.sum()==len(group)
    tp=np.diag(c)
    x=[tp.sum()/len(group),np.mean(2*tp/(c.sum(axis=0)+c.sum(axis=1))),np.mean(tp/c.sum(axis=1))]
    assert np.allclose(x,expected[['accuracy','macro_f1','balanced_accuracy']].astype(float),rtol=1e-10)
    assert expected['correct']==tp.sum()
for (model,k,form),p in cross.groupby(['model','split','validation']):
    assert set(p.seed_id)==holdouts[(k,form)]
    if form=='Whole harvest':
        assert p.harvest.nunique()==4 and set(p.seed_id)==set(m[m.batch.isin(p.harvest.unique())].seed_id)
    validate(p,checks.loc[(model,k,form)])
v=read('vision_scores.csv').set_index(['model','trial'])
for (model,trial),p in read('vision_predictions.csv').groupby(['model','trial']):
    assert set(p.seed_id)==set(m[m.split=='test'].seed_id)
    validate(p,v.loc[(model,trial)])
b=read('icc_simulation.csv.gz')
for r in read('icc_intervals.csv').itertuples():
    assert len(b)==r.replicates==5000 and (b[r.trait]==0).sum()==r.zero_boundary
    assert np.allclose(np.quantile(b[r.trait],[.025,.975]),[r.boot_low,r.boot_high])
h=read('hue_by_seed.csv.gz')
dif=abs((h.chromatic_mean_deg-h.original_mean_deg+180)%360-180)
summary=read('hue_summary.csv')
assert summary.groupby(['level','name']).peak_lower_deg.nunique().eq(1).all()
assert len(read('spearman_by_harvest.csv'))==56
t=read('offline_timing.csv').query("role=='timed'")
assert len(t)==5 and np.allclose(t.seconds*t.images_second,2426)
out={'image_records':len(d),'verified_cross_configurations':len(checks),'verified_cross_predictions':len(cross),
     'verified_CNN_pipelines':len(v),'zero_saturation_removal_over_5_degrees':int((dif>5).sum()),
     'max_hue_change':float(dif.max()),'benchmark_median_s':float(t.seconds.median()),
     'median_images_per_minute':float(t.images_min.median()),'all_checks_passed':True}
print(json.dumps(out,indent=2))
report(out,'verification.json')

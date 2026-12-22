"""Read the archived, immutable PoplarSeed-VIS records."""
from pathlib import Path
from hashlib import sha256
import json
import os
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score

HERE = Path(__file__).resolve().parent
S1 = HERE.parents[1] / 'Supplementary_Data_S1'
S2 = HERE.parents[1] / 'Supplementary_Data_S2'
OUT = Path(os.environ.get('POPLAR_RESULTS', HERE.parent / 'reproduced')).resolve()
OUT.mkdir(parents=True,exist_ok=True)
def save(df, name):
    dest=OUT/name
    tmp=dest.with_name('partial_'+name)
    df.to_csv(tmp,index=False,float_format='%.13g',compression={'method':'gzip','mtime':0} if name.endswith('.gz') else None)
    tmp.replace(dest)
def report(o,name):
    (OUT/name).write_text(json.dumps(o,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def hash_file(path):
    return sha256(path.read_bytes()).hexdigest()

def inputs():
    d=pd.read_csv(S1/'data/seed_features.csv')
    m=pd.read_csv(S1/'data/image_manifest.csv').set_index('seed_id').loc[d.seed_id].reset_index()
    assert len(d)==d.seed_id.nunique()==len(m)==m.seed_id.nunique()==2426
    assert d.batch.nunique()==13 and d.variety.nunique()==7
    for x,y in [('seed_id','seed_id'),('split','split'),('variety','material'),('batch','batch')]:
        assert np.array_equal(d[x],m[y]),x
    assert (d.batch.str.rsplit('-',n=1).str[0]==d.variety).all()
    assert d.pixel_sha256.nunique()==len(d)
    assert set(d.split)=={'train','test'} and (d.split=='train').sum()==1940
    assert d.groupby('batch').split.nunique().eq(2).all()
    g=json.loads((S1/'data/analysis_feature_sets.json').read_text())
    assert len(g['Without Texture'])==68 and len(g['Combined'])==92
    assert set(g['Without Texture'])==set(g['Morphology']+g['Color'])
    return d,m,g

def scores(y,p):
    return dict(n=len(y),correct=int((y==p).sum()),accuracy=float((y==p).mean()),
                macro_f1=float(f1_score(y,p,average='macro')),
                balanced_accuracy=float(balanced_accuracy_score(y,p)))

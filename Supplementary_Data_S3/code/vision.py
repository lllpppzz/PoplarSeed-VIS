"""ResNet-18 image baselines using a fixed ImageNet representation. No project labels in extraction."""
from itertools import product
from pathlib import Path
from joblib import parallel_config
import platform
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
import torchvision
from torchvision.models import resnet18
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from common import S1, OUT, inputs, hash_file, report, save, scores

WEIGHT = 'resnet18-f37072fd.pth'
CHECKSUM = 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
SEEDS = (42,43,44)
RATES = (0.001,0.003)
EPOCHS = (10,25,50)
def linear_head(x,y,xx,rate,epochs,seed):
    torch.manual_seed(seed)
    scaler=StandardScaler().fit(x)
    fit=torch.from_numpy(scaler.transform(x).astype('float32'))
    val=torch.from_numpy(scaler.transform(xx).astype('float32'))
    yy=torch.as_tensor(y,dtype=torch.long)
    head=nn.Linear(x.shape[1],7)
    opt=torch.optim.AdamW(head.parameters(),lr=rate,weight_decay=.01)
    gen=torch.Generator().manual_seed(seed+100)
    answers={}
    for epoch in range(1,max(epochs)+1):
        for ids in torch.randperm(len(y),generator=gen).split(128):
            opt.zero_grad(set_to_none=True)
            loss=nn.functional.cross_entropy(head(fit[ids]),yy[ids])
            loss.backward()
            opt.step()
        if epoch in epochs:
            with torch.no_grad():
                answers[epoch]=head(val).argmax(1).numpy()
    return answers

def extract(m):
    weights=Path(torch.hub.get_dir())/'checkpoints'/WEIGHT
    local=Path.cwd()/('official-'+WEIGHT)
    if local.is_file():
        weights=local
    if not weights.exists():
        weights.parent.mkdir(exist_ok=True,parents=True)
        torch.hub.download_url_to_file('https://download.pytorch.org/models/'+WEIGHT,str(weights),hash_prefix=CHECKSUM)
    net=resnet18(weights=None)
    if hash_file(weights)!=CHECKSUM:
        raise ValueError('Unexpected weights')
    net.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
    net.fc=nn.Identity()
    net.eval()
    net.requires_grad_(False)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net.to(device)
    mean=np.array([.485,.456,.406],dtype='float32')
    sd=np.array([.229,.224,.225],dtype='float32')
    parts=[]
    with torch.inference_mode():
        for i in range(0,len(m),64):
            batch=[]
            for p in m.image_path.iloc[i:i+64]:
                with Image.open(S1/p) as im:
                    rgb=np.asarray(im.convert('RGB').resize((224,224),Image.Resampling.BILINEAR))
                batch.append(rgb)
            z=(np.asarray(batch,dtype='float32')/255-mean)/sd
            tensor=torch.from_numpy(z).permute(0,3,1,2).contiguous()
            parts.append(net(tensor.to(device)).cpu().numpy())
    X=np.concatenate(parts)
    assert X.shape==(2426,512) and np.isfinite(X).all()
    np.savez_compressed(OUT/'resnet18_features.npz',seed_id=m.seed_id.to_numpy(dtype=str),features=X)
    return X.astype('float64'),device

def main():
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    d,m,_=inputs()
    X,device=extract(m)
    meta={'sha256':CHECKSUM,'weights':WEIGHT,'torch':torch.__version__,'torchvision':torchvision.__version__,
          'hardware':torch.cuda.get_device_name() if device=='cuda' else platform.processor(),
          'target':'recorded source','input':'whole 230x230 RGB resized to 224x224 with PIL bilinear interpolation',
          'classifier_features':'512 pooled frozen values','primary_seed':42}
    print('Features',X.shape,meta,flush=True)
    ids=np.flatnonzero(d.split.to_numpy()=='train')
    test=np.flatnonzero(d.split.to_numpy()=='test')
    codes,classes=pd.factorize(d.variety,sort=True)
    labs=classes.to_numpy()
    f=pd.read_csv(S1/'data/tuning_cv_fold_manifest.csv').set_index('seed_id')
    assert set(f.index)==set(d.seed_id.iloc[ids])
    folds=f.loc[d.seed_id.iloc[ids],'selection_validation_fold'].to_numpy()
    cv=[(np.flatnonzero(folds!=k),np.flatnonzero(folds==k)) for k in range(1,6)]
    for a,b in cv:
        assert set(ids[a]).isdisjoint(ids[b]) and not set(test)&set(ids[a])
    candidates=[]
    for rate in RATES:
        for fold,(a,b) in enumerate(cv,1):
            predictions=linear_head(X[ids[a]],codes[ids[a]],X[ids[b]],rate,EPOCHS,SEEDS[0])
            for epochs,pr in predictions.items():
                candidates.append(dict(rate=rate,epochs=epochs,fold=fold,**scores(codes[ids[b]],pr)))
    ftab=pd.DataFrame(candidates)
    save(ftab,'vision_head_validation.csv')
    sel=ftab.groupby(['rate','epochs'],as_index=False).macro_f1.mean()
    best=sel.sort_values(['macro_f1','epochs','rate'],ascending=[False,True,True]).iloc[0]
    rate=float(best.rate)
    steps=int(best.epochs)
    meta.update(head_rate=rate,head_epochs=steps)
    records=[]; byseed=[]
    def record(model,trial,p):
        records.append(dict(model=model,trial=trial,**scores(codes[test],p)))
        byseed.append(pd.DataFrame({'model':model,'trial':trial,'seed_id':d.seed_id.iloc[test],
                                    'source':labs[codes[test]],'prediction':labs[p]}))
    for seed in SEEDS:
        record('ResNet18-linear',seed,linear_head(X[ids],codes[ids],X[test],rate,[steps],seed)[steps])
    print('Linear head',records,flush=True)
    # The same 30 candidate pairs and inner-fold manifest as for the handcrafted SVM.
    grid={'svc__C':[.1,1,10,50,100],'svc__gamma':[.0001,.001,.01,.1,1.,'scale']}
    gs=GridSearchCV(make_pipeline(StandardScaler(),SVC()),grid,cv=cv,scoring='f1_macro',
                    error_score='raise',refit=True,n_jobs=5,pre_dispatch=6)
    with parallel_config(backend="threading"):
        gs.fit(X[ids],codes[ids])
    save(pd.DataFrame(gs.cv_results_).drop(columns=['mean_fit_time','std_fit_time','mean_score_time','std_score_time']),'vision_svm_validation.csv')
    record('ResNet18-SVM',0,gs.predict(X[test]))
    meta.update(svm_parameters=gs.best_params_,svm_cv_macro_f1=float(gs.best_score_))
    save(pd.DataFrame(records),'vision_scores.csv')
    save(pd.concat(byseed),'vision_predictions.csv')
    report(meta,'vision_settings.json')
    print(records,flush=True)

if __name__=='__main__':
    main()

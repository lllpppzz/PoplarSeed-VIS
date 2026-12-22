"""Time the offline pipeline in isolation, then search for file duplicates and visually similar records."""
import io
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import os,platform,sys,tempfile,time
import numpy as np
import pandas as pd
import cv2
from PIL import Image
from scipy.spatial.distance import cdist
from common import S1, OUT, inputs,save,report
sys.path.insert(0,str(S1/'code'))
import phenotype_core as core

def measure(row,target):
    img=core.read_rgb(S1/row.image_path)
    mask,_=core.segment_seed(img)
    data={**core.morphology(mask),**core.color_features(img,mask),
          **core.texture_features(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY),mask)}
    Image.fromarray(mask.astype('uint8')*255).save(target/(row.seed_id+'.png'))
    return data

def timing(d,m,g):
    rows=list(m.itertuples(index=False))
    a=d[g['Combined']].to_numpy()
    time_rows=[]
    cv2.setNumThreads(1)
    for run in range(6):
        with tempfile.TemporaryDirectory() as tmp:
            target=__import__('pathlib').Path(tmp)
            start=time.perf_counter()
            with ThreadPoolExecutor(max_workers=8) as executor:
                values=list(executor.map(lambda r:measure(r,target),rows))
            df=pd.DataFrame(values)
            df.insert(0,'seed_id',m.seed_id)
            df.to_csv(target/'descriptors.csv',index=False)
            elapsed=time.perf_counter()-start
            b=df[g['Combined']].to_numpy()
            assert np.allclose(a,b,rtol=1e-10,atol=1e-10)
            assert len(list(target.glob('*.png')))==len(rows)
            time_rows.append(dict(run=run,role='warmup' if run==0 else 'timed',seconds=elapsed,
                images=len(rows),images_min=60*len(rows)/elapsed,images_second=len(rows)/elapsed,
                max_difference=np.max(np.abs(a-b))))
            print(time_rows[-1],flush=True)
    save(pd.DataFrame(time_rows),'offline_timing.csv')
    cpu=platform.processor()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as reg:
            cpu=winreg.QueryValueEx(reg,'ProcessorNameString')[0]
    report({'cpu':cpu,'os':platform.platform(),'python':platform.python_version(),
            'workers':8,'opencv_threads':1,'opencv':cv2.__version__},'timing_platform.json')

def images(m):
    hist=[]
    keys=[]
    tagsets=[]
    for row in m.itertuples():
        with Image.open(S1/row.image_path) as im:
            tagsets.append(set(im.tag_v2.keys()))
            a=np.array(im.convert('RGB'))
        with Image.open(S1/row.mask_path) as im:
            fg=np.array(im)>0
        keys.append(sha256(a.tobytes()).hexdigest())
        b=np.where(fg[:,:,None],a.astype(np.float32)-128,0.)
        hist.append(cv2.resize(b,(48,48),interpolation=cv2.INTER_AREA).ravel())
    hashes=pd.Series(keys)
    assert not hashes.duplicated().any()
    tr=np.flatnonzero(m.split=='train');te=np.flatnonzero(m.split=='test')
    h=np.asarray(hist);h=h/np.linalg.norm(h,axis=1)[:,None]
    sim=h[te]@h[tr].T
    links=tr[sim.argmax(axis=1)]
    tab=pd.DataFrame({'test_id':m.seed_id.to_numpy()[te],'nearest_train':m.seed_id.to_numpy()[links],
                      'cosine':sim.max(axis=1)}).sort_values('cosine',ascending=False)
    save(tab,'nearest_training_image.csv')
    report({'unique_decoded_rgb':hashes.nunique(),'n_pairs':int(sim.size),
            'highest_cosine':float(sim.max()),'all_tiff_tag_ids':sorted(set.union(*tagsets)),
            'images':len(m),'distinct_ids':int(m.seed_id.nunique())},'image_audit.json')
if __name__=='__main__':
    d,m,g=inputs()
    images(m)
    timing(d,m,g)

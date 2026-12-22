"""Run from a fresh checkout before regenerating outputs."""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import csv, io
root=Path(__file__).resolve().parent
def validate(digest,content,name):
    if sha256(content).hexdigest()!=digest: raise ValueError(name)
for rel in ['','Supplementary_Data_S2','Supplementary_Data_S3']:
    folder=root/rel
    for line in (folder/'SHA256SUMS.txt').read_text(encoding='utf-8-sig').splitlines():
        digest,name=line.split(maxsplit=1)
        validate(digest,(folder/name).read_bytes(),name)
with ZipFile(root/'Supplementary_Data_S1.zip') as z:
    def data(name):return z.read('Supplementary_Data_S1/'+name)
    for line in data('SHA256SUMS.txt').decode('utf-8-sig').splitlines():
        digest,name=line.split(maxsplit=1)
        validate(digest,data(name),name)
    records=list(csv.DictReader(io.StringIO(data('data/image_manifest.csv').decode('utf-8-sig'))))
    assert len(records)==len({r['seed_id'] for r in records})==2426
    with ZipFile(root/'date.zip') as a:
        for r in records:
            validate(r['image_sha256'],data(r['image_path']),r['image_path'])
            validate(r['image_sha256'],a.read(r['archive_relative_path']),r['archive_relative_path'])
            validate(r['mask_sha256'],data(r['mask_path']),r['mask_path'])
    assert data('data/source_records.csv')==(root/'source_records.csv').read_bytes()
print('All checksums verified. 2,426 image and mask pairs, seven sources and 13 harvests.')

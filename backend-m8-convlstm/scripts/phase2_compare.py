"""Read every Kaggle entry, preserving the original per-fold aggregation."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT=Path(__file__).resolve().parents[2]


def compare():
    grouped=defaultdict(list)
    with ZipFile(ROOT/'icbps_result.zip') as z, (ROOT/'evidence/US23_checkpoints.csv').open('x',newline='') as f:
        table=json.loads(z.read('results.json'))
        out=csv.writer(f)
        cols=[f'{s}_{m}_{h}' for s in ('check','unseen') for m in ('auc','ap') for h in (3,5,10)]
        out.writerow(['file','sha256','check_pairs','unseen_pairs',*cols])
        for key,d in sorted(table.items()):
            filename=key.replace(' | ','_').replace(', ','_').replace(' ','')+'.pt'
            digest=hashlib.sha256(z.read(filename)).hexdigest()
            splits=[np.array([v for c in d[t].values() for v in c.values()]) for t in ('check','unseen')]
            metrics=np.concatenate([v.mean(0).T.ravel() for v in splits])
            grouped[key.rsplit(' | ',1)[0]].append(metrics)
            out.writerow([filename,digest,*map(len,splits),*metrics])
        assert sum(n.endswith('.pt') for n in z.namelist())==len(table)==60
    with (ROOT/'evidence/US23_models.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['configuration','folds',*cols])
        for config,arr in sorted(grouped.items(),key=lambda item:-np.mean(item[1],0)[1]):
            assert len(arr)==5
            avg=np.mean(arr,0)
            w.writerow([config,len(arr),*avg])
            print(config,avg[[0,1,2,6,7,8]].round(4))


if __name__=='__main__':
    compare()


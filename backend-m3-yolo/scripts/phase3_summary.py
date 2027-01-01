"""Summarise one-to-one matches separately for the two kinds of annotations."""
import csv
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parents[2]/'evidence'
with (root/'US24_counts.csv').open() as f:
    rows=list(csv.DictReader(f))
assert len(rows)==800
with (root/'US24_count_metrics.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow(['split','camera','size','confidence','mae','precision','recall','median_ms'])
    for split in ('val','test'):
        for camera in ('mall','station'):
            for size in (640,960):
                for conf in (.1,.15,.2,.25,.35):
                    match=[r for r in rows if r['camera']==camera and r['split']==split and int(r['size'])==size and float(r['confidence'])==conf]
                    assert len(match)==(20 if camera=='mall' else 21 if split=='val' else 19)
                    mark,count,hits,ms=(np.array([float(r[k]) for r in match]) for k in ('marked','found','matched','ms'))
                    result=[split,camera,size,conf,round(np.abs(mark-count).mean(),2),
                            round(hits.sum()/count.sum(),3),round(hits.sum()/mark.sum(),3),round(np.median(ms),1)]
                    w.writerow(result)
                    if camera=='station' and split=='val':
                        print(*result)



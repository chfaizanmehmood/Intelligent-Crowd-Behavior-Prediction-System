"""Constrain validation false-positive rates for each scene behaviour separately."""
import json
import numpy as np

from phase2_calibrate import E, OUT, CACHE, st, bh, bf, RISK, samples, assess, partition
from phase2_panel import prepare, tune, report


def strict(score, y, ids, budget=.03):
    if min(len(np.unique(ids[y])),len(np.unique(ids[~y]))) < 3:
        return None
    # Choose the smallest observed positive threshold meeting the negative budget.
    candidates=np.unique(score[y & (score>0)])
    neg=np.sort(score[~y])
    fp=len(neg)-np.searchsorted(neg,candidates)
    valid=candidates[fp<=budget*len(neg)]
    return float(valid[0]) if len(valid) else None


def main():
    d=st.Data('real')
    check,test=partition(d)
    valfile=OUT/'check.npz'
    val=prepare(d,valfile,check)
    levels={label:[] for label in bh.ALL[:4]}
    checks=[]
    for (unit,label,h),(s,y,ids) in samples(d,valfile,check):
        if unit!='scene' or label not in levels:
            continue
        cutoff=strict(s,y,ids)
        levels[label].append(cutoff)
        checks.append(dict(label=label,h=h,cutoff=cutoff,validation=assess(s,y,cutoff)))
    thresholds=np.array([levels[bh.ALL[b]] for b in RISK]).T
    timing=tune(val,thresholds)
    results=dict(thresholds=levels,timing=timing,validation=report(val,thresholds,timing),
                 test=report(prepare(d,CACHE/'corridor.npz',test),thresholds,timing),checks=checks)
    print(levels,timing)
    for split in ('validation','test'):
        for mode,rows in results[split].items():
            print(split,mode,'balanced/specificity/recall/changes',[(round(r['balanced'],3),round(r['specificity'],3),round(r['recall'],3),r['changes']) for r in rows])
    with (E/'US23_strict.json').open('x') as f:
        json.dump(results,f,indent=2)


if __name__=='__main__':
    main()


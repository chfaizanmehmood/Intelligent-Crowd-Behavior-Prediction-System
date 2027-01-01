"""Fit operating points on the original check split. Keep the corridor test separate."""
import json
import numpy as np
from phase2_validation import OUT, partition, st, bh, bf
from phase1_score import metrics, future, MIN_COUNT, CACHE, RISK

E = bf.ROOT / 'evidence'


def samples(data, path, expected):
    with np.load(path) as z:
        ids, end, s, c = (z[k] for k in ('ids','end','scores','counts'))
    assert np.array_equal(np.unique(ids),expected)
    for i in expected:
        assert np.array_equal(end[ids==i],data.ends(i))
    valid = c >= MIN_COUNT
    for j,h in enumerate(bf.HORIZONS):
        t = future(data.y,end,h)
        for b,label in enumerate(bh.ALL):
            score = s[:,j,b]
            take = valid & ~data.y[end,b]
            yield ('block',label,h), (score[take],t[:,b][take],ids[np.nonzero(take)[0]])
            # One peak per scene and behaviour, matching the live regular-coverage policy.
            use = valid.any((1,2))
            peak = np.where(valid,score,-1).max((1,2))
            truth = (valid & t[:,b]).any((1,2))
            yield ('scene',label,h), (np.round(peak[use].astype(float),5),truth[use],ids[use])


def operating_point(score,y,ids,scene):
    """Optimise block F1 or scene balanced accuracy, grouping equal scores together."""
    pos_runs=len(np.unique(ids[y]))
    neg_runs=len(np.unique(ids[~y]))
    result=dict(positive_runs=pos_runs,negative_runs=neg_runs,cutoff=None)
    if min(pos_runs,neg_runs)<3:
        return result
    order=np.argsort(-score)
    s=score[order]
    last=np.flatnonzero(np.r_[s[1:]!=s[:-1],True] & (s>0))
    if not len(last):
        return result
    tp=np.cumsum(y[order])[last]
    fp=last+1-tp
    objective=(tp/y.sum()-fp/(~y).sum()) if scene else 2*tp/(last+1+y.sum())
    idx=int(np.argmax(objective))
    if objective[idx] <= 0:
        return result
    result['cutoff']=float(s[last[idx]])
    return result


def assess(score,y,cutoff):
    if cutoff is None:
        return dict(positives=int(y.sum()),n=len(y))
    result=metrics(y,score>=cutoff)
    nneg=int((~y).sum())
    result['specificity']=round(1-result['fp']/nneg,6) if nneg else None
    return result


def main():
    data=st.Data('real')
    check,test=partition(data)
    fits={}
    for key,(s,y,ids) in samples(data,OUT/'check.npz',check):
        fit=operating_point(s,y,ids,key[0]=='scene')
        fit['validation']=assess(s,y,fit['cutoff'])
        fit['validation_old']=assess(s,y,.30)
        fits[key]=fit
    rows=[]
    for key,(s,y,ids) in samples(data,CACHE/'corridor.npz',test):
        fit=fits[key]
        rows.append(dict(unit=key[0],label=key[1],horizon=key[2],**fit,
                         test=assess(s,y,fit['cutoff']),test_old=assess(s,y,.30)))
    with (E/'US23_thresholds.json').open('x') as f:
        json.dump(rows,f,indent=2,allow_nan=False)
    for r in rows:
        print(r['unit'],r['label'],r['horizon'],r['positive_runs'],r['cutoff'],r['test'].get('f1'))


if __name__=='__main__':
    main()


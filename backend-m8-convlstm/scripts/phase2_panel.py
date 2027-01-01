"""Separate scene-level thresholds from regional onset scores and evaluate the operator display."""
import itertools
import json
import numpy as np

from phase2_calibrate import OUT, E, CACHE, bf, bh, st, MIN_COUNT, RISK, future, metrics
from phase2_validation import partition


def prepare(data, path, runs):
    with np.load(path) as z:
        ids,end,c,s=(z[k] for k in ('ids','end','counts','scores'))
    assert np.array_equal(np.unique(ids),runs)
    ok=c>=MIN_COUNT
    keep=ok.any((1,2))
    pk=np.round(np.where(ok[:,None,None],s,-1).max((-1,-2)).astype(float),5)
    targets=np.stack([(future(data.y,end,h)[:,RISK].any(1)&ok).any((1,2)) for h in bf.HORIZONS],1)
    return pk[:,:,RISK],targets,keep,np.r_[True,ids[1:]!=ids[:-1]]


def gate(x,valid,reset,configs):
    """Replay binary warning decisions at two samples per second. Each column is one policy."""
    rise,fall,release=np.asarray(configs).T
    active=np.zeros(x.shape[1:],bool)
    elapsed=np.zeros_like(active,int)
    results=np.zeros_like(x,bool)
    for i,v in enumerate(x):
        if reset[i] or not valid[i]:
            active.fill(False)
            elapsed.fill(0)
        if valid[i]:
            changing=np.where(active,v<release,v>=1)
            elapsed=np.where(changing,elapsed+1,0)
            toggle=elapsed>np.where(active,fall,rise)*bh.RATE
            active^=toggle
            elapsed[toggle]=0
            results[i]=active
    return results


def stats(y,alert,valid,reset):
    a=alert[valid]
    t=y[valid]
    m=metrics(t,a)
    adjacent=valid[1:] & valid[:-1] & ~reset[1:]
    flips=int(((alert[1:]!=alert[:-1])&adjacent).sum())
    tn=int((~t & ~a).sum())
    specificity=tn/max(1,int((~t).sum()))
    return dict(**m,specificity=specificity,balanced=(m['recall']+specificity)/2,
                signal_rate=float(a.mean()),changes=flips)


def tune(val, thresholds):
    # Smooth independently of the test set. Prefer balanced accuracy, penalise rapid switches.
    configs=list(itertools.product((.5,1,1.5),(1,2,3,5),(.8,.95,1.)))
    s,y,use,reset=val
    risk=(s/thresholds).max(2)
    out=gate(np.repeat(risk[:,:,None],len(configs),2),use,reset,configs)
    def objective(k):
        values=[stats(y[:,j],out[:,j,k],use,reset) for j in range(3)]
        return np.mean([v['balanced']-.25*v['changes']/v['n'] for v in values])
    return configs[max(range(len(configs)),key=objective)]


def report(dataset,thresholds,config):
    s,y,use,reset=dataset
    old=s.max(2)/.30
    new=(s/thresholds).max(2)
    table={}
    for mode,ratio,timing in [('old',old,(1,5,.8)),('calibrated_raw',new,(0,0,1)),('candidate',new,config)]:
        a=gate(ratio[:,:,None],use,reset,[timing])[:,:,0]
        table[mode]=[stats(y[:,j],a[:,j],use,reset) for j in range(3)]
    return table


def main():
    data=st.Data('real')
    check,test=partition(data)
    val=prepare(data,OUT/'check.npz',check)
    fitted=json.loads((E/'US23_thresholds.json').read_text())
    levels={label:[next(r['cutoff'] for r in fitted if r['unit']=='scene' and r['label']==label and r['horizon']==h)
                   for h in bf.HORIZONS] for label in bh.ALL[:4]}
    thresholds=np.array([levels[bh.ALL[b]] for b in RISK]).T
    timing=tune(val,thresholds)
    print('rise/drop/release',timing)
    results=dict(thresholds=levels,timing=timing,validation=report(val,thresholds,timing),
                 test=report(prepare(data,CACHE/'corridor.npz',test),thresholds,timing))
    for split in ('validation','test'):
        for mode,rows in results[split].items():
            print(split,mode,'balanced/specificity/recall/changes',[(round(r['balanced'],3),round(r['specificity'],3),round(r['recall'],3),r['changes']) for r in rows])
    with (E/'US23_panel.json').open('x') as f:
        json.dump(results,f,indent=2)


if __name__=='__main__':
    main()


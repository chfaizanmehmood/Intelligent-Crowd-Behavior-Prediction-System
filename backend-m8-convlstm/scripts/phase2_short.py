"""Independent short entrance recordings excluded from Kaggle by minimum length."""
import json
import numpy as np
import torch
from phase2_validation import load_forecast, st, bf, bh, OUT
from phase2_calibrate import E, RISK
from phase2_panel import prepare, report


def main():
    torch.set_num_threads(2)
    model=load_forecast()
    d=st.Data('real')
    runs=np.flatnonzero((d.length>=37)&(d.length<51)&~d.tilt)
    assert not set(d.name[runs]) & set(d.name[d.length>=51])
    end=np.concatenate([d.ends(i) for i in runs])
    ids=np.repeat(runs,[len(d.ends(i)) for i in runs])
    parts=[model.predict(d.cut(end[k:k+12])[0]) for k in range(0,len(end),12)]
    scores,counts=(np.concatenate(q) for q in zip(*parts))
    dest=OUT/'short.npz'
    with dest.open('xb') as f:
        np.savez_compressed(f,scores=scores,counts=counts,end=end,ids=ids)
    dataset=prepare(d,dest,runs)
    print('New recordings',len(runs),'windows',len(end))
    results={}
    for source in ('panel','strict'):
        p=json.loads((E/('US23_'+source+'.json')).read_text())
        thresholds=np.array([p['thresholds'][bh.ALL[b]] for b in RISK]).T
        results[source]=report(dataset,thresholds,p['timing'])
        for k,rows in results[source].items():
            print(source,k,[(r['n'],r['positives'],r['fp'],r['fn']) for r in rows])
    with (E/'US23_short.json').open('x') as f:
        json.dump(results,f,indent=2)


if __name__=='__main__':
    main()


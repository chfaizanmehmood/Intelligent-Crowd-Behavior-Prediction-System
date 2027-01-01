"""Research only. Calibrate rare outputs on separate generated scenarios, never in production."""
from collections import defaultdict
import json
import numpy as np
import torch

from phase2_calibrate import E, st, bh, bf, operating_point, assess, MIN_COUNT
from phase2_validation import load_forecast


def main():
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    d=st.Data('simulated')
    model=load_forecast()
    families=defaultdict(list)
    for i in np.flatnonzero(d.test & ~d.tilt & (d.length>=51)):
        families[d.name[i].rsplit('_',1)[0]].append(i)
    samples=defaultdict(list)
    for name,pool in sorted(families.items()):
        # Avoid the three runs already inspected in Phase 1.
        omit=set(np.linspace(0,len(pool)-1,3,dtype=int))
        runs=[i for j,i in enumerate(pool) if j not in omit][:4]
        assert len(runs)==4
        print(name, *d.name[runs])
        for k,i in enumerate(runs):
            e=d.ends(i)
            parts=[model.predict(d.cut(e[a:a+12])[0]) for a in range(0,len(e),12)]
            scores,counts=(np.concatenate(q) for q in zip(*parts))
            for j,h in enumerate(bf.HORIZONS):
                for b in range(4,7):
                    use=(counts>=MIN_COUNT)&~d.y[e,b]
                    samples[bh.ALL[b],h,k//2].append((scores[:,j,b][use],d.y[e+h*bh.RATE,b][use],np.full(use.sum(),i)))
    result=[]
    for name in bh.ALL[4:]:
        for h in bf.HORIZONS:
            s,y,ids=(np.concatenate(q) for q in zip(*samples[name,h,0]))
            fit=operating_point(s,y,ids,False)
            a,t,r=(np.concatenate(q) for q in zip(*samples[name,h,1]))
            assert not set(ids)&set(r)
            result.append(dict(label=name,horizon=h,**fit,test_runs=len(set(r[t])),
                               test=assess(a,t,fit['cutoff']),test_old=assess(a,t,.30)))
    with (E/'US23_synthetic_only.json').open('x') as f:
        json.dump(result,f,indent=2)


if __name__=='__main__':
    main()


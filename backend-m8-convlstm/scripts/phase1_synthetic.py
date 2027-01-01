"""Separate synthetic stress test, no selection on scores or labels."""
from collections import defaultdict

import numpy as np
import torch

from phase1_infer import st, bf, load_forecast, MIN_COUNT
from phase1_score import behaviour_results, future, smooth_blocks, save


def main():
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    data = st.Data('simulated')
    model = load_forecast()
    groups = defaultdict(list)
    for i in np.flatnonzero(data.test & ~data.tilt & (data.length >= 51)):
        groups[data.name[i].rsplit('_',1)[0]].append(i)
    blocks = defaultdict(list)
    # Three runs spread across each generator family, chosen without looking at the labels.
    for family, pool in sorted(groups.items()):
        chosen = np.array(pool)[np.linspace(0,len(pool)-1,min(3,len(pool)),dtype=int)]
        print(family, *data.name[chosen])
        for i in chosen:
            end = data.ends(i)
            pred = [model.predict(data.cut(end[k:k+12])[0]) for k in range(0,len(end),12)]
            scores, counts = (np.concatenate(a) for a in zip(*pred))
            eligible = counts >= MIN_COUNT
            for j,h in enumerate(bf.HORIZONS):
                truth = future(data.y,end,h)
                smooth = smooth_blocks(scores[:,j],eligible)
                for b in range(7):
                    take = eligible & ~data.y[end,b]
                    blocks[b,h].append((i,truth[:,b][take],scores[:,j,b][take],smooth[:,b][take]))
    save('synthetic', behaviour_results(blocks,data,groups=['all']))


if __name__ == '__main__':
    main()

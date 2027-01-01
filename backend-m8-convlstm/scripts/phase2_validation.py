"""Rebuild only the deployed checkpoint's original calibration partition."""
import numpy as np
import torch

from phase1_infer import bf, bh, st, gt, load_forecast

OUT = bf.ROOT / 'tmp/phase2'


def partition(data):
    eligible = data.length >= 30 + bf.HORIZONS[-1] * bh.RATE + 1
    train, check = gt.split(data, np.flatnonzero(eligible & (data.place != 'corridor')))
    test = np.flatnonzero(eligible & (data.place == 'corridor') & ~data.tilt)
    check = check[~data.tilt[check]]
    assert not set(data.name[check]) & set(data.name[np.r_[train,test]])
    return check, test


def replay():
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    OUT.mkdir(exist_ok=True)
    model = load_forecast()
    data = st.Data('real')
    check, test = partition(data)
    print(model.name,'validation runs',len(check),'test runs',len(test))
    end = np.concatenate([data.ends(i) for i in check])
    ids = np.repeat(check,[len(data.ends(i)) for i in check])
    print('validation windows',len(end))
    parts = [model.predict(data.cut(end[k:k+12])[0]) for k in range(0,len(end),12)]
    scores, counts = (np.concatenate(v) for v in zip(*parts))
    with (OUT/'check.npz').open('xb') as f:
        np.savez_compressed(f,scores=scores,counts=counts,end=end,ids=ids)
    print('Saved',scores.shape)


if __name__ == '__main__':
    replay()


"""Replay held-out overhead trajectory maps, without changing any checkpoint."""
import io
import json
from zipfile import ZipFile

import numpy as np
import torch

import gpu_training as gt
from m8_convlstm.operational_forecast import load_forecast, MIN_COUNT

st, bf, bh = gt.st, gt.bf, gt.bh
CACHE = bf.ROOT / 'tmp/phase1'
TITLE = 'large, 8 s'


def replay():
    torch.set_num_threads(2)
    torch.set_flush_denormal(True)
    CACHE.mkdir(exist_ok=True)
    data = st.Data('real')
    hidden, bf.MEMORY = gt.SETTINGS[TITLE]
    usable = data.length >= 30 + bf.HORIZONS[-1] * bh.RATE + 1
    with ZipFile(bf.ROOT / 'icbps_result.zip') as z, torch.inference_mode():
        ref = json.loads(z.read('results.json'))
        for fold, place in enumerate(st.PLACES):
            dest = CACHE / (place + '.npz')
            if dest.exists():
                continue
            print('Starting', place)
            if place == 'corridor':
                model = load_forecast()
                net, line = model.net, model.line
            else:
                train, _ = gt.split(data, np.flatnonzero(usable & (data.place != place)))
                # Kaggle saved ConvLSTM weights only. Rebuild its original logistic input.
                with torch.inference_mode(False):
                    line = st.line_for([(data, train)], fold)
                net = bf.make_net(hidden)
                raw = z.read('large_8s_real_' + place + '.pt')
                net.load_state_dict(torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True))
                net.eval()
            runs = np.flatnonzero(usable & (data.place == place) & ~data.tilt)
            end = np.concatenate([data.ends(i) for i in runs])
            ids = np.repeat(runs, [len(data.ends(i)) for i in runs])
            scores, counts = [], []
            for k in range(0, len(end), 12):
                x = data.cut(end[k:k+12])[0]
                scores.append(net(torch.from_numpy(x), line(x)).sigmoid().numpy())
                counts.append(bf.simple_numbers(x)[..., 0])
            scores, counts = np.concatenate(scores), np.concatenate(counts)
            # Check the exact every-second subset originally reported by Kaggle.
            keep = (end - data.start[ids] - bf.MEMORY + 1) % 2 == 0
            e = end[keep]
            _, truth, _ = data.cut(e)
            calm = ~data.y[e].astype(bool) & (counts[keep] >= MIN_COUNT)[:, None]
            expected = ref[TITLE + ' | real | ' + place]['unseen']['above']
            gaps = []
            for b, label in enumerate(bh.ALL):
                if label not in expected:
                    continue
                for h, pair in enumerate(expected[label]):
                    got = st.judge({'m': scores[keep]}, truth.astype(bool), calm, ids[keep], b, h)[0]
                    gaps.extend(abs(np.array(got['m']) - pair))
            gap = max(gaps, default=0.)
            print(place, len(runs), len(end), 'Kaggle checks', len(gaps), 'max difference', gap)
            if gap > .005:
                print('Outside recovery tolerance. Exploratory evaluation only.', place)
            if not np.isfinite(gaps).all():
                raise ValueError('Kaggle replay mismatch')
            with dest.open('xb') as f:
                np.savez_compressed(f, scores=scores, counts=counts, ids=ids, end=end)


if __name__ == '__main__':
    replay()

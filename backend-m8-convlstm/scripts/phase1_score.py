"""Score exact future block states. Count pending as no warning issued, never as a Safe label."""
import csv
from zipfile import ZipFile
import json
import subprocess
from pathlib import Path

import numpy as np

from phase1_infer import CACHE, bf, st, bh, MIN_COUNT
from m8_convlstm.operational_forecast import SUPPORTED, PREVIEW_COUNT

OUT = bf.ROOT / 'evidence'
RISK = [0, 1, 3]


def metrics(y, alert):
    tp = int((y & alert).sum())
    fp = int((~y & alert).sum())
    fn = int((y & ~alert).sum())
    ratio = lambda a, b: round(a/b, 6) if b else None
    return dict(n=len(y), positives=int(y.sum()), tp=tp, fp=fp, fn=fn,
                accuracy=ratio(len(y)-fp-fn, len(y)), precision=ratio(tp, tp+fp),
                recall=ratio(tp, tp+fn), f1=ratio(2*tp, 2*tp+fp+fn))


def future(labels, end, h):
    return labels[end + bh.RATE * h]


def smooth_blocks(scores, eligible):
    """Offline ablation only. Same binary Warning gate per block at a fixed 2 Hz."""
    active = np.zeros(scores.shape[1:], bool)
    streak = np.zeros_like(active, dtype=int)
    result = np.empty_like(scores, dtype=bool)
    for j, score in enumerate(scores):
        active &= eligible[j]
        changing = eligible[j] & np.where(active, score < .24, score >= .30)
        streak = np.where(changing, streak+1, 0)
        flip = streak > np.where(active, 5*bh.RATE, bh.RATE)
        active ^= flip
        streak[flip] = 0
        result[j] = active
    return result


def panel(clips):
    js = Path(__file__).with_name('phase1_panel.mjs')
    raw = subprocess.check_output(['node', str(js)], input=json.dumps(clips).encode())
    return [np.array(c) for c in json.loads(raw)]


def rows_for_run(scores, counts):
    maximum = counts.max((1, 2))
    threshold = np.where(maximum >= MIN_COUNT, MIN_COUNT, PREVIEW_COUNT)
    allowed = counts >= threshold[:, None, None]
    peaks = np.where(allowed[:, None, None], scores[:, :, :4], -1).max((-1, -2))
    rows = []
    for i, m in enumerate(maximum):
        p = [[dict(score=round(float(s), 5)) for s in col] for col in peaks[i].T] if m >= PREVIEW_COUNT else []
        rows.append(dict(timeS=i/bh.RATE, peaks=p))
    return dict(labels=SUPPORTED, rows=rows), allowed


def runs():
    for place in st.PLACES:
        with np.load(CACHE / (place + '.npz')) as z:
            scores, count, ids, end = (z[k] for k in ('scores','counts','ids','end'))
            for i in np.unique(ids):
                pick = ids == i
                yield place, i, end[pick], scores[pick], count[pick]


def exact_start(labels, end, h):
    """A new local episode begins at exactly +h, absent from issue until one step before target."""
    on = future(labels, end, h).copy()
    for offset in range(h * bh.RATE):
        on &= ~labels[end + offset]
    return on


def collect(y):
    blocks = {(b,h): [] for b in range(7) for h in bf.HORIZONS}
    clips, targets, info, starts = [], [], [], []
    for place, i, end, scores, count in runs():
        eligible = count >= MIN_COUNT
        clip, allowed = rows_for_run(scores, count)
        clips.append(clip)
        target = []
        info.append((place, i, end, eligible.any((1,2))))
        now = y[end]
        for j, h in enumerate(bf.HORIZONS):
            truth = future(y, end, h)
            target.append((truth[:, RISK].any(1) & allowed).any((1,2)))
            smoothed = smooth_blocks(scores[:, j], eligible)
            onset = exact_start(y, end, h)
            for b in range(7):
                event = onset[:, b] & eligible
                starts.append(dict(place=place, run=int(i), horizon=h, behaviour=bh.ALL[b],
                                   starts=int(onset[:, b].sum()), eligible=int(event.sum()),
                                   raw_hits=int((scores[:, j,b][event] >= .30).sum()),
                                   gate_hits=int(smoothed[:,b][event].sum())))
                take = eligible & ~now[:, b]
                blocks[b,h].append((i, truth[:, b][take], scores[:, j,b][take], smoothed[:, b][take]))
        targets.append(np.stack(target, 1))
    return blocks, info, targets, clips, starts


def behaviour_results(blocks, data, groups=None):
    for (b,h), items in blocks.items():
        for group in groups or ['all', *st.PLACES]:
            take = [q for q in items if group == 'all' or data.place[q[0]] == group]
            y, score, smooth = (np.concatenate([q[k] for q in take]) for k in (1,2,3))
            nruns = sum(int(q[1].any()) for q in take)
            auc = bf.auc(score,y) if y.any() and not y.all() else None
            ap = bf.average_precision(score,y) if y.any() else None
            for name, alert in [('raw',score >= .30), ('block_gate_experiment',smooth)]:
                yield dict(group=group, behaviour=bh.ALL[b], horizon=h, mode=name, positive_runs=nruns,
                           auc=auc if name=='raw' else None, ap=ap if name=='raw' else None, **metrics(y,alert))


def panel_results(info, targets, levels):
    for j,h in enumerate(bf.HORIZONS):
        for subset in ['all','regular','corridor']:
            for k,mode in enumerate(('old_with_still','raw','stable')):
                ys,alerts = [],[]
                flips = pending = missing = false_runs = negatives = 0
                for (place,i,end,regular),t,l in zip(info,targets,levels):
                    if subset == 'corridor' and place != subset:
                        continue
                    state = l[:, j, k]
                    missing += int((state == -2).sum())
                    valid = regular if subset == 'regular' else state != -2
                    pending += int(((state == -1) & valid).sum())
                    prev = None
                    for v, ok in zip(state, valid):
                        if not ok:
                            prev = None
                        elif v >= 0:
                            flips += int(prev is not None and v != prev)
                            prev = v
                    alert = state >= 1
                    false = valid & alert & ~t[:,j]
                    false_runs += int((false & ~np.r_[False,false[:-1]]).sum())
                    negatives += int((valid & ~t[:,j]).sum())
                    ys.append(t[valid,j])
                    alerts.append(alert[valid])
                yield dict(subset=subset, horizon=h, mode=mode, flips=flips, pending=pending,
                           unavailable=missing, false_segments=false_runs,
                           false_segments_per_negative_min=round(false_runs*60*bh.RATE/negatives,4) if negatives else None,
                           **metrics(np.concatenate(ys),np.concatenate(alerts)))


def save(name, records):
    records = list(records)
    with (OUT / ('US22_'+name+'.csv')).open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def audit(data):
    """Compare every available archived metric at its original sampling interval."""
    with ZipFile(bf.ROOT/'icbps_result.zip') as z:
        ref = json.loads(z.read('results.json'))
    for place in st.PLACES:
        key = 'large, 8 s | real | ' + place
        with np.load(CACHE / (place + '.npz')) as z:
            ids, end = z['ids'], z['end']
            use = (end - data.start[ids] - bf.MEMORY + 1) % 2 == 0
            e = end[use]
            scores = z['scores'][use]
            eligible = z['counts'][use] >= MIN_COUNT
            for label, arr in ref[key]['unseen']['above'].items():
                b = bh.ALL.index(label)
                take = eligible & ~data.y[e,b]
                for j,h in enumerate(bf.HORIZONS):
                    y = data.y[e+h*bh.RATE,b][take]
                    score = scores[:,j,b][take]
                    for m, fn in enumerate((bf.auc,bf.average_precision)):
                        local, original = fn(score,y), arr[j][m]
                        yield dict(place=place,behaviour=label,horizon=h,metric=fn.__name__,
                                   local=local,kaggle=original,gap=abs(local-original),
                                   within_recovery_tolerance=abs(local-original)<=.005)


def main():
    data = st.Data('real')
    blocks, info, targets, clips, starts = collect(data.y)
    print('runs',len(info),'windows',sum(len(t) for t in targets))
    levels = panel(clips)
    save('behaviour',behaviour_results(blocks, data))
    save('panel',panel_results(info,targets,levels))
    save('starts',starts)
    save('audit',audit(data))
    save('runs',(dict(run=int(i),name=data.name[i],place=place,windows=len(end),regular=int(reg.sum()))
                 for place,i,end,reg in info))


if __name__ == '__main__':
    main()

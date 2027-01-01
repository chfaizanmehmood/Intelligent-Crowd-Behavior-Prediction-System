"""Render the Phase 1 CSV evidence into a compact, readable report."""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / 'evidence'


def read(name):
    with (E / ('US22_'+name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def pct(v):
    return f'{100*float(v):.1f}%' if v not in (None,'') else '—'


def table(headers, rows):
    yield '| ' + ' | '.join(headers) + ' |'
    yield '| ' + ' | '.join(['---']*len(headers)) + ' |'
    for row in rows:
        yield '| ' + ' | '.join(map(str,row)) + ' |'
    yield ''


def local(rows, group):
    heads = ['Behaviour','+s','Runs with positives','Positive / eligible','AUC','Always absent accuracy',
             'Raw accuracy','Precision','Recall','Raw F1','Gated F1']
    selected = [r for r in rows if r['group']==group]
    for a,b in zip(selected[::2],selected[1::2]):
        assert (a['behaviour'],a['horizon'])==(b['behaviour'],b['horizon'])
        assert int(a['positives'])==int(a['tp'])+int(a['fn'])
        assert a['mode']=='raw' and b['mode']=='block_gate_experiment'
    return table(heads,(
        [a['behaviour'],a['horizon'],a['positive_runs'],a['positives']+' / '+a['n'],
         f"{float(a['auc']):.3f}" if a['auc'] else '—',
         pct(1-int(a['positives'])/int(a['n'])) if int(a['n']) else '—',
         *[pct(a[key]) for key in ('accuracy','precision','recall','f1')],pct(b['f1'])]
        for a,b in zip(selected[::2],selected[1::2])))


def report():
    runs, local_rows, panel, starts, audit = map(read,['runs','behaviour','panel','starts','audit'])
    n = sum(int(r['windows']) for r in runs)
    assert len(set(r['run'] for r in runs))==134 and len(starts)==len(runs)*21
    yield '# Phase 1 · Forecast evaluation'
    yield ''
    yield f'{len(runs)} staged recordings, {n:,} issue times, 3 horizons and 7 model outputs. The main test uses measured pedestrian trajectories. See [methods, videos and limitations](US22_methods.md) before interpreting the figures.'
    yield ''
    yield '## Main finding'
    yield ''
    yield 'Smoothing reduced switching but kept the warning active during more negative samples. The 10-second panel almost always warned. A baseline that warns continuously was about as accurate. The display is experimental. Neither this test nor the downloaded demos validate a Dangerous classification.'
    yield ''
    yield from table(['Lead','Always warn accuracy','Raw signal rate','Smoothed signal rate','Raw accuracy','Smoothed accuracy'], (
        [str(h)+' s',pct(int(a['positives'])/int(a['n'])),
         *[pct((int(r['tp'])+int(r['fp']))/int(r['n'])) for r in (a,b)],pct(a['accuracy']),pct(b['accuracy'])]
        for h in [3,5,10] for a,b in [[r for r in panel if r['subset']=='all' and int(r['horizon'])==h and r['mode']!='old_with_still']]))
    yield '## Local forecasting across five held-out groups'
    yield ''
    yield 'Only areas where the behaviour is absent at issue time and at least five people are observed qualify. Positive means present at the exact target time. A dash indicates an undefined metric. Fewer than three positive runs provide insufficient evidence. Where there are zero positives, accuracy only reflects negatives and cannot measure detection. Gated F1 is a separate local experiment using the dashboard timing rule.'
    yield ''
    yield from local(local_rows,'all')
    for sub,title in [('all','All available forecasts'),('regular','Standard coverage only'),('corridor','Deployed checkpoint on its held-out corridor group')]:
        yield '## Dashboard comparison · '+title
        yield ''
        yield 'Warning or Dangerous counts as a signal. The proxy target is future congestion, opposing flow or density build-up anywhere in an eligible block. This measures a behaviour signal, not verified danger. Pending counts as no signal. Flips count changes between confirmed display levels.'
        yield ''
        yield from table(['+s','Mode','Scored','Pending','Flips','False positives','Missed','Accuracy','Precision','Recall','F1'],
                         ([r[k] for k in ('horizon','mode','n','pending','flips','fp','fn')]+
                          [pct(r[k]) for k in ('accuracy','precision','recall','f1')] for r in panel if r['subset']==sub))
    yield '## Local starts at the exact lead time'
    yield ''
    yield 'A start must be absent from issuance through the sample immediately before target. Count only hits at that lead, including held signals. Sparse starts are listed but excluded from the hit rate. Multiple blocks can describe a single event.'
    yield ''
    rows=[]
    for a in local_rows:
        if a['group']!='all' or a['mode']!='raw':
            continue
        matches = [r for r in starts if (r['behaviour'],r['horizon'])==(a['behaviour'],a['horizon'])]
        total,avail,raw,gate = [sum(int(r[k]) for r in matches) for k in ('starts','eligible','raw_hits','gate_hits')]
        rows.append([a['behaviour'],a['horizon'],total,avail,raw,gate,pct(raw/avail if avail else None),pct(gate/avail if avail else None)])
    yield from table(['Behaviour','+s','Starts','Eligible','Raw hits','Gated hits','Raw hit rate','Gated hit rate'],rows)
    yield '## Deployed model alone · corridor'
    yield ''
    yield from local(local_rows,'corridor')
    yield '## Kaggle replay audit'
    yield ''
    yield 'All folds use frozen weights. Only the corridor fold uses the deployed bundle. Other logistic inputs were reconstructed from training data. Values over the prior 0.005 absolute tolerance require review. Do not substitute these bundles into production.'
    yield ''
    for place in sorted(set(r['place'] for r in audit)):
        gaps=[float(r['gap']) for r in audit if r['place']==place]
        yield f'- {place} · {sum(g>.005 for g in gaps)} of {len(gaps)} outside tolerance, maximum gap {max(gaps):.5f}'
    yield ''
    yield '## Synthetic stress test only'
    yield ''
    yield 'Reserved generated scenarios evaluated separately with the deployed checkpoint. Do not combine with real recordings.'
    yield ''
    yield from local(read('synthetic'),'all')


if __name__ == '__main__':
    content='\n'.join(report())
    with (E/'US22_results.md').open('x',encoding='utf-8') as f:
        f.write(content+'\n')

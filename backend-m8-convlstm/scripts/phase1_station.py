"""Independent necessary-condition check, using MOT20 full-body pedestrian annotations."""
import csv
import json
from zipfile import ZipFile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def main():
    with ZipFile(ROOT / 'data/phase1_demo/MOT20Labels.zip') as z:
        folder = 'MOT20Labels/train/MOT20-02/'
        print(z.read(folder+'seqinfo.ini').decode())
        with z.open(folder+'gt/gt.txt') as f:
            a = np.loadtxt(f, delimiter=',')
    a = a[(a[:,6]==1) & (a[:,7]==1)]
    # Original coordinates are one-based. Player copy is uniformly downsampled by two.
    feet = np.c_[a[:,2]-1+a[:,4]/2,a[:,3]-1+a[:,5]] / [1920,1080] * [16,9]
    frames = {k: feet[a[:,0]==k] for k in np.unique(a[:,0])}
    demo = json.loads((ROOT/'tmp/phase1/MOT20-02.json').read_text())
    with (ROOT/'evidence/US22_station.csv').open('x',newline='') as f:
        w = csv.writer(f)
        w.writerow(['time','horizon','provisional','score_congestion','x','y','people_now','people_at_target'])
        for row in demo['rows']:
            for h, p in zip(demo['horizonsS'],row['peaks'][0]):
                now = round(row['timeS']*25)+1
                future = now + h*25
                if future not in frames:
                    continue
                origin = [p['x'],p['y']]
                def count(k):
                    r = frames[k]-origin
                    return int(((r>=0)&(r<3)).all(1).sum())
                w.writerow([row['timeS'],h,row['provisional'],p['score'],*origin,count(now),count(future)])
                if p['score']>=.3 and h==10:
                    print(row['timeS'], 'to', round(row['timeS']+h,1), p['score'], origin, count(now), count(future))


if __name__ == '__main__':
    main()

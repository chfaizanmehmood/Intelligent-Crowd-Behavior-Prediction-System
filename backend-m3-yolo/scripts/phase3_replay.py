"""Replay station and street through the experimental counting configuration only."""
import sys
import json
from dataclasses import replace
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'backend-m8-convlstm/scripts'))
from phase1_demo import ForecastOnly, YoloPersonDetector
from m3_yolo.config import DetectionSettings


def replay():
    torch.set_num_threads(2)
    detector=YoloPersonDetector.from_settings(replace(DetectionSettings(),confidence=.15))
    for name in ('MOT17-03','MOT20-02'):
        video=ROOT/'data/phase1_demo'/(name+'.mp4')
        job=ForecastOnly('evaluation',video,0,detector,(None,None,None),'',window=sys.maxsize)
        job._run()
        result=job.forecast.result()
        assert not result['error']
        rows=result['rows']
        print(name,len(job.steps),len(rows),'regular',sum(bool(r['peaks']) and not r['provisional'] for r in rows),
              'provisional',sum(r['provisional'] for r in rows))
        with (ROOT/'tmp/phase2'/(name+'.json')).open('x') as f:
            json.dump(result,f)


if __name__=='__main__':
    replay()


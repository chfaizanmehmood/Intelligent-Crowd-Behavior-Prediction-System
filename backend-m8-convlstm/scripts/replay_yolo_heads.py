"""Experimental replay with head-box centres mapped into the existing image grid."""
import sys
from pathlib import Path
import torch
from phase1_demo import ForecastOnly, ROOT, YoloPersonDetector


def main():
    if len(sys.argv) not in (3, 4):
        raise SystemExit('Usage: replay_yolo_heads.py CHECKPOINT VIDEO [OUTPUT_JSON]')
    weights, video = map(Path, sys.argv[1:3])
    if not weights.is_file() or not video.is_file():
        raise SystemExit('Provide existing checkpoint and video files')
    torch.set_num_threads(2)
    detector = YoloPersonDetector(weights, confidence=.10, imgsz=960)
    # Head boxes flow through the existing density anchor at their bottom centre.
    if detector._load().names != {0: 'head'}:
        raise ValueError('Expected a single head class')
    job = ForecastOnly('head-replay', video, 0, detector, (None,None,None), '', window=sys.maxsize)
    job._run()
    result = job.forecast.result()
    if result['error']:
        raise RuntimeError(result['error'])
    rows = result['rows']
    print('Forecasts',len(rows),'regular',sum(bool(r['peaks']) and not r['provisional'] for r in rows))
    import json
    output = Path(sys.argv[3]) if len(sys.argv) == 4 else ROOT/'tmp/us26_head_forecast.json'
    with output.open('x') as f:
        json.dump(result,f)


if __name__ == '__main__':
    main()


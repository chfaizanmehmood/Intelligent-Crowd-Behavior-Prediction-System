"""Exercise the real YOLO, density, flow and rolling ConvLSTM path in isolation."""
import sys
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'icbps-backend-m1-m2'), str(ROOT / 'backend-pipeline'),
                *[str(p) for p in ROOT.glob('backend-m*-*')]]
import torch
from icbps_pipeline.live import LiveAnalysis
from m3_yolo.detector import YoloPersonDetector


class ForecastOnly(LiveAnalysis):
    def _save(self):
        pass  # Do not write to application storage.

    def _run_rules(self, detections, grid_flows):
        return {}  # The offline M6 rule report isn't needed here.


def main():
    torch.set_num_threads(2)
    clip = sys.argv[1] if len(sys.argv) > 1 else 'MOT17-03'
    (ROOT / 'tmp/phase1').mkdir(exist_ok=True)
    video = ROOT / 'data/phase1_demo' / (clip + '.mp4')
    detector = YoloPersonDetector(ROOT / 'backend-m3-yolo/models/yolov8n.pt', confidence=.25)  # Phase 1 baseline
    # Disable the independent panic model by keeping its window beyond this clip.
    session = ForecastOnly('demo', video, 0, detector, (None, None, None), '', window=sys.maxsize)
    session._run()
    result = session.forecast.result()
    if result['error']:
        raise RuntimeError(result['error'])
    counts = [s['count'] for s in session.steps]
    rows = result['rows']
    print(len(counts), 'steps, counts', min(counts), max(counts), 'forecasts', len(rows),
          'regular', sum(bool(r['peaks']) and not r['provisional'] for r in rows),
          'sparse', sum(r['provisional'] for r in rows))
    with (ROOT / 'tmp/phase1' / (clip + '.json')).open('x') as f:
        json.dump(result, f)


if __name__ == '__main__':
    main()

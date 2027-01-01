"""Fixed frame sets for YOLOv8n count and detection benchmarking on two cameras."""
import csv
import time
import zipfile
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from mall_counting import matched
from m3_yolo.config import DetectionSettings
from m3_yolo.detector import YoloPersonDetector

ROOT = Path(__file__).resolve().parents[2]
MALL = ROOT / 'data/real/mall/mall_dataset'
DEMO = ROOT / 'data/phase1_demo'


def match_boxes(gt, boxes):
    if not len(boxes) or not len(gt):
        return 0
    a,b = gt[:,None], np.asarray(boxes)[None]
    both = np.maximum(0,np.minimum(a[...,2:],b[...,2:])-np.maximum(a[...,:2],b[...,:2])).prod(-1)
    area = lambda r: (r[...,2:]-r[...,:2]).prod(-1)
    iou = both / np.maximum(1e-8, area(a)+area(b)-both)
    count = 0
    while iou.max() >= .5:
        r,c = np.unravel_index(iou.argmax(),iou.shape)
        count += 1
        iou[r,:] = iou[:,c] = 0
    return count


def frames():
    with np.load(MALL/'mall_gt.npz') as g:
        starts = np.r_[0,np.cumsum(g['counts'])]
        pts = g['points']
    for i in range(24,2000,50):
        im = cv2.imread(str(MALL/'frames'/f'seq_{i+1:06d}.jpg'))
        yield 'mall',i,im,pts[starts[i]:starts[i+1]],i<1000
    with zipfile.ZipFile(DEMO/'MOT20Labels.zip') as z:
        with z.open('MOT20Labels/train/MOT20-02/gt/gt.txt') as f:
            a = np.loadtxt(f,delimiter=',')
    a = a[(a[:,6]==1)&(a[:,7]==1)]
    cap = cv2.VideoCapture(str(DEMO/'MOT20-02.mp4'))
    for i in range(30,2750,68):
        cap.set(1,i)
        ok,im = cap.read()
        assert ok and round(cap.get(1))==i+1
        boxes = a[a[:,0]==i+1,2:6].copy()
        boxes[:,:2] -= 1
        boxes[:,2:] += boxes[:,:2]
        yield 'station',i,im,boxes/2,i<1391
    cap.release()


def main():
    torch.set_num_threads(2)
    detector = YoloPersonDetector.from_settings(replace(DetectionSettings(),confidence=.1))
    assert detector.weights.is_file()
    with (ROOT/'evidence/US24_counts.csv').open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['camera','frame','split','size','confidence','marked','found','matched','ms'])
        for camera,i,image,gt,val in frames():
            for size in (640,960):
                detector.imgsz=size
                # Preserve the current extraction grid and evaluate only detector settings.
                h,width=image.shape[:2]
                scale=min(1,640/max(h,width))
                src=cv2.resize(image,(round(width*scale),round(h*scale)),interpolation=cv2.INTER_AREA) if scale<1 else image
                start=time.perf_counter()
                people=detector.detect(src)
                ms=round((time.perf_counter()-start)*1000,2)
                for conf in (.1,.15,.2,.25,.35):
                    boxes=[np.array([p.x1,p.y1,p.x2,p.y2])/scale for p in people if p.confidence>=conf]
                    hits=(matched if camera=='mall' else match_boxes)(gt,boxes)
                    w.writerow([camera,i,'val' if val else 'test',size,conf,len(gt),len(boxes),hits,ms])
            f.flush()
    print('Completed both cameras')


if __name__=='__main__':
    main()


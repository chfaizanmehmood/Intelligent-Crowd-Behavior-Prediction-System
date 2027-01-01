import cv2,numpy as np,torch,zipfile
from ultralytics import YOLO
torch.set_num_threads(2)
with zipfile.ZipFile('data/phase1_demo/MOT20Labels.zip') as z:
 a=np.loadtxt(z.open('MOT20Labels/train/MOT20-02/gt/gt.txt'),delimiter=',')
a=a[(a[:,6]==1)&(a[:,7]==1)]
x=(a[:,2]-1+a[:,4]/2)/2
y=(a[:,3]-1+a[:,5]*.1)/2
cap=cv2.VideoCapture('data/phase1_demo/MOT20-02-walkway.mp4')
assert (cap.get(3),cap.get(4),cap.get(5))==(640,360,25)
models=[YOLO('tmp/yolov8-head-scut.pt'),YOLO('backend-m3-yolo/models/yolov8n.pt')]
errors=[[],[],[]]
for i in range(30,2750,68):
 cap.set(1,i)
 ok,im=cap.read()
 assert ok
 target=int(((a[:,0]==i+1)&(x>=140)&(x<780)&(y>=96)&(y<456)).sum())
 for j,(m,size,c) in enumerate([(models[0],640,.1),(models[0],960,.1),(models[1],640,.15)]):
  count=len(m.predict(im,device='cpu',classes=[0],conf=c,imgsz=size,max_det=1000,verbose=False)[0].boxes)
  errors[j].append(abs(count-target))
 print(i,target,*(v[-1] for v in errors),flush=True)
print('MAE head640 head960 body640',*[round(float(np.mean(v)),2) for v in errors])


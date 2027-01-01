"""Check whether an overhead cap detector transfers to Mall without retraining."""
import cv2
import torch
import numpy as np
import overhead_eye as eye


def main():
    torch.set_num_threads(2)
    folder=eye.ROOT/'data/real/mall/mall_dataset'
    gt=np.load(folder/'mall_gt.npz')
    indices=list(range(24,2000,50))
    true=gt['counts'][indices]
    net=eye.make_eye()
    net.load_state_dict(torch.load(eye.OUT/'fold0.pt',map_location='cpu',weights_only=True))
    net.eval()
    for scale in (1.,.5):
        found=[]
        with torch.inference_mode():
            for i in indices:
                frame=cv2.imread(str(folder/'frames'/f'seq_{i+1:06d}.jpg'),0)
                image=cv2.resize(frame,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
                logits=net(torch.from_numpy(eye.light(image))[None,None])
                found.append(len(eye.peaks(logits.sigmoid().numpy()[0,0])))
        print('scale',scale,'frames',len(true),'marked mean',true.mean(),'head estimates mean',np.mean(found),'MAE',np.mean(abs(true-found)))


if __name__=='__main__':
    main()


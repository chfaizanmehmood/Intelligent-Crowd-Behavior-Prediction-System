"""Fit a zero-second readout on frozen ConvLSTM scores, using the original training split."""
import numpy as np
import torch

from phase2_validation import st, gt, bf, load_forecast
from m8_convlstm.operational_forecast import DEFAULT_BUNDLE


def main():
    torch.set_num_threads(2)
    data=st.Data('real')
    model=load_forecast()
    train,_=gt.split(data,np.flatnonzero((data.length>=51)&(data.place!='corridor')))
    runs=train[~data.tilt[train]]
    ends=np.concatenate([data.ends(i)[np.linspace(0,len(data.ends(i))-1,5,dtype=int)] for i in runs])
    x,y=[],[]
    for k in range(0,len(ends),12):
        end=ends[k:k+12]
        scores,counts=model.predict(data.cut(end)[0])
        mask=counts>=5
        x.append(scores.transpose(0,3,4,1,2)[mask].reshape(-1,21))
        y.append(data.y[end].transpose(0,2,3,1)[mask,:4])
    x=torch.tensor(np.concatenate(x))
    y=torch.tensor(np.concatenate(y),dtype=torch.float32)
    torch.manual_seed(0)
    model=torch.nn.Linear(21,4)
    opt=torch.optim.LBFGS(model.parameters(),max_iter=120,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss=torch.nn.functional.binary_cross_entropy_with_logits(model(x),y)+.0001*model.weight.square().mean()
        loss.backward()
        return loss
    opt.step(closure)
    print(len(runs),len(ends),len(x),y.sum(0).tolist(),float(closure()))
    with DEFAULT_BUNDLE.with_suffix('.current.pt').open('xb') as f:
        torch.save(dict(model.state_dict()),f)


if __name__=='__main__':
    main()


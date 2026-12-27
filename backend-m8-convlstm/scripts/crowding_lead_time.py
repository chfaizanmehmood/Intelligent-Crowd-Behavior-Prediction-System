"""Can dangerous crowding be foreseen 10 s ahead? Measured positions (Juelich crowd-queue data), leave-one-run-out logistic test."""
import glob,numpy as np
S=[]
for f in sorted(glob.glob("data/juelich/crowdqueue/rating_data/1) Rating data/*.txt")):
    a=np.array([[float(v) for v in l.split()[:4]] for l in open(f,encoding="utf-8",errors="ignore") if l.strip() and l.strip()[0].isdigit()])
    T=[]
    ids=a[:,0].astype(int); prev={}
    for k in range(0,int(a[:,1].max())+1,5):          # 5 steps/s, same as the website
        m=a[:,1]==k; p=a[m,2:4]; now=dict(zip(ids[m],p))
        up=p[p[:,1]>0]                                 # still in front of the gate
        d=((up[:,None]-up[None])**2).sum(-1)<.564**2 if len(up) else np.zeros((1,1))   # people within a 1 m2 circle
        n=d.sum(1); sp=[np.hypot(*(now[i]-prev[i]))*5 for i in now if i in prev]
        near=((up**2).sum(1)<2**2).sum(); T.append([n.max() if len(up) else 0,np.sort(n)[-10:].mean() if len(up) else 0,near,len(up),np.mean(sp) if sp else 0]); prev=now
    S.append((f[-24:-17].strip("\\ "),np.array(T,float)))
sm=lambda v,w=5:np.array([v[max(0,i-w+1):i+1].mean() for i in range(len(v))])
for n,T in S: print(n,len(T)/5,"s  crowding (mean of 10 most crowded, people/m2) every ~1/8:",*sm(T[:,1])[np.linspace(4,len(T)-1,9).astype(int)].round(1))
H,W=50,25
def feats(T,i):
    w=T[max(0,i-W+1):i+1]; r=w[-5:].mean(0); return np.r_[r,r-w[:5].mean(0)]
for th in(5,6,7):
    on=[];rows=[]
    for j,(n,T) in enumerate(S):
        c=sm(T[:,1]); y=c>=th
        for i in range(W-1,len(T)-H): rows.append((j,i,y[i],y[i+1:i+H+1].any(),*feats(T,i)))
        s=next((i for i in range(len(y)-10) if y[i:i+10].all()),None); on.append(s)
    R=np.array(rows,float); calm=R[R[:,2]==0]; res=np.zeros(len(calm))
    for j in range(14):
        tr=calm[calm[:,0]!=j]; te=calm[:,0]==j
        if not te.any() or len(set(tr[:,3]))<2: continue
        mu,sd=tr[:,4:].mean(0),tr[:,4:].std(0)+1e-6; X=np.c_[np.ones(len(tr)),(tr[:,4:]-mu)/sd]; b=np.zeros(X.shape[1])
        for _ in range(60):
            q=1/(1+np.exp(-X@b)); w=q*(1-q)+1e-6; b+=np.linalg.solve((X.T*w)@X+3*np.eye(len(b)),X.T@(tr[:,3]-q)-3*b)
        res[te]=1/(1+np.exp(-np.c_[np.ones(te.sum()),(calm[te,4:]-mu)/sd]@b))
    y=calm[:,3]; pos,neg=res[y==1],res[y==0]; auc=(pos[:,None]>neg[None]).mean() if len(pos) and len(neg) else float("nan")
    late=[s for s in on if s is not None and s>=W-1+H]
    print(f"\ndanger = {th}/m2: onsets at s {[None if s is None else s/5 for s in on]}; {len(late)} runs leave room for 10 s warning; calm windows {len(calm)}, danger within 10 s in {y.mean():.0%}; AUC {auc:.2f}")
    for cut in(.5,.7):
        a=res>=cut; ok=[ (lambda k:(on[j]-k[0])/5 if len(k) else 0)(calm[(calm[:,0]==j)&a&(calm[:,1]<on[j]),1]) for j in range(14) if on[j] is not None and on[j]>=W-1+H]
        print(f"  alarm at {cut}: precision {y[a].mean() if a.any() else 0:.2f}, recall {a[y==1].mean() if (y==1).any() else 0:.2f}; first alarm before onset, s: {[round(float(v),1) for v in ok]}")

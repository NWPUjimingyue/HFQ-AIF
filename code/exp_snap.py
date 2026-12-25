import numpy as np, pickle
from exp_hyper import build
from hgcore import *
out={}
# nucleation snapshots on small hypergraphs (N=100) at low and high overlap
for frac,lab in [(3.0,'lowT'),(0.0,'highT')]:
    tri,pairs,rng=build(100,frac,11); T=overlap_T(tri,100)[0]
    net=Net(100,tri,pairs,Params(alpha=0.1,beta=0.8,Q=20)); rng=np.random.default_rng(5)
    x=np.full(100,0.05); snaps=[]
    for r in np.arange(0.60,0.86,0.01):
        t,X,_=simulate_stoch(net,lambda t: r,x,30,rng=rng,mode='HO'); x=X[-1]; snaps.append((r,X[-10:].mean(0)))
    out[lab]=dict(tri=tri,pairs=pairs,T=T,snaps=snaps); print(lab,T,flush=True)
# seeded cascade snapshots HO vs PW (N=100, same seed set)
tri,pairs,rng=build(100,3.0,12)
for mode in ['HO','PW']:
    net=Net(100,tri,pairs,Params(alpha=0.1,beta=0.8,Q=200)); r2=np.random.default_rng(3); idx=r2.choice(100,12,replace=False)
    t,X,_=simulate_stoch(net,lambda t: 0.78,np.full(100,0.1),20,mode=mode,rng=r2)
    t,X,_=simulate_stoch(net,lambda t: 0.78,X[-1],60,mode=mode,rng=r2,clamp=(idx,1.0,20),record_every=2.0)
    out['seed_'+mode]=dict(tri=tri,pairs=pairs,idx=idx,t=t,X=X); print(mode,(X[-1]>0.7).mean(),flush=True)
pickle.dump(out,open('out/snap.pkl','wb'))

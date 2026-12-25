import numpy as np, pickle
from exp_hyper import build, sweep
from hgcore import *
# (rho, T) phase diagram: extra overlap levels
res={}
rhos=np.round(np.arange(0.50,0.901,0.01),3)
for frac in [0.02,0.07,0.14,0.28,0.55,1.2]:
    for rep in range(3):
        tri,pairs,rng=build(1000,frac,200+rep); T=overlap_T(tri,1000)[0]
        net=Net(1000,tri,pairs,Params(alpha=0.1,beta=0.8,Q=20))
        fw=sweep(net,'HO',rhos,0.05,rng,Q=20); bw=sweep(net,'HO',rhos[::-1],0.95,rng,Q=20)[::-1]
        res[(frac,rep)]=dict(T=T,fw=fw,bw=bw)
    print('H2b',frac,round(T,3),flush=True); pickle.dump(res,open('out/H2b.pkl','wb'))
# (rho, Q) phase diagram for HO vs PW: extra noise levels
res2={}
rhos=np.round(np.arange(0.40,0.951,0.01),3)
for Q in [15,30,100]:
    for mode in ['HO','PW']:
        for rep in range(2):
            tri,pairs,rng=build(1000,3.0,100+rep); net=Net(1000,tri,pairs,Params(alpha=0.1,beta=0.8,Q=Q))
            fw=sweep(net,mode,rhos,0.05,rng,Q=Q); bw=sweep(net,mode,rhos[::-1],0.95,rng,Q=Q)[::-1]
            res2[(Q,mode,rep)]=(fw,bw)
        print('H1d',Q,mode,flush=True); pickle.dump(res2,open('out/H1d.pkl','wb'))

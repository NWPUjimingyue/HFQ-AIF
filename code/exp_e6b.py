import numpy as np, pickle
from gridsim import Grid
from controllers import *
res={}
for c,lamv in [('FT',0.19),('MP',0.19),('FT',0.20)]:
    for s in range(4):
        g=Grid(seed=10+s); B=Beliefs(g,1.0); ctrl={'FT':FixedTime,'MP':MaxPressure}[c](g,B); N=[];SV=[]
        prev=np.zeros(g.L)
        tot_served=np.zeros(g.L)
        for t in range(4*3600):
            if t%DT==0: o,_=g.observe(1.0); B.update(o); ctrl.decide(t)
            before=g.served.copy()
            g.step(lamv)
            tot_served+=g.served-before if np.all(g.served>=before) else g.served
            if t>=1800 and t%10==0:
                N.append(g.n.copy()); SV.append(tot_served.copy()); tot_served[:]=0
        res[(c,lamv,s)]=(np.array(N),np.array(SV)); print(c,lamv,s,flush=True)
pickle.dump(res,open('out/E6b.pkl','wb'))

import numpy as np, pickle
from run_one import run
from analyze_grid import ramp_metrics
T=8*3600; lo,hi=0.02,0.26; lam=lambda t: lo+(hi-lo)*(t/(T/2) if t<T/2 else (T-t)/(T/2)); res={}
for pb in [0.0,0.05,0.1,0.2]:
    for s in range(4):
        rec,g=run('FT',lam,T,seed=s,record=60,Gkw=dict(p_box=pb)); res[(pb,s)]=(rec,dict(delay=g.veh_sec/max(g.cum_exit,1),exits=g.cum_exit))
    M=[ramp_metrics(res[(pb,s)][0]) for s in range(4)]
    print(pb,'lam_b',np.round([m['lam_b'] for m in M],3),'lam_r',np.round([m['lam_r'] for m in M],3),'f_hi',np.mean([m['f_hi'] for m in M]).round(0),'grid',np.mean([m['grid'] for m in M]).round(2),flush=True)
pickle.dump(res,open('out/Ebox.pkl','wb'))

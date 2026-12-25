import numpy as np, pickle, sys
from run_one import run
from marl import make_policy, MLP
from analyze_grid import ramp_metrics
T=8*3600; lo,hi=0.02,0.26; lam=lambda t: lo+(hi-lo)*(t/(T/2) if t<T/2 else (T-t)/(T/2))
for tag in ['','_v2']:
    net=pickle.load(open(f'out/marl_net{tag}.pkl','rb')); pol=make_policy(net); M=[]
    for seed in [101,102,103]:   # validation seeds (not used in evaluation)
        rec,g=run('MARL',lam,T,seed=seed,record=60,policy=pol); m=ramp_metrics(rec); m['delay']=g.veh_sec/max(g.cum_exit,1); m['exits']=g.cum_exit; M.append(m)
    print(tag or 'v1', 'lam_b',np.round([m['lam_b'] for m in M],3),'lam_r',np.round([m['lam_r'] for m in M],3),'f_hi',np.mean([m['f_hi'] for m in M]).round(0),'delay',np.mean([m['delay'] for m in M]).round(0),'exits',np.mean([m['exits'] for m in M]).round(0),flush=True)

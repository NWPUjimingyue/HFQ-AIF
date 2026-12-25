import numpy as np, pickle, os, sys
import __main__, marl
from marl import make_policy
__main__.MLP=marl.MLP
from run_one import run
from analyze_grid import smooth
T3=3*3600; ramp=lambda t: 0.12+0.18*t/T3
def lam_b(rec):
    d=smooth(rec[:,2],5); i=np.where(d>0.45)[0]; return rec[i[0],1] if len(i) else 0.30
for tag,press in [('','0'),('_v3','1')]:
    os.environ['PRESS']=press; marl.PRESS=(press=='1')
    net=pickle.load(open(f'out/marl_net{tag}.pkl','rb')); pol=make_policy(net); L=[];D=[]
    for s in [100,101,102,103]:
        r1,_=run('MARL',ramp,T3,seed=s,record=60,policy=pol); L.append(lam_b(r1))
        r2,g=run('MARL',lambda t:0.20,7200,seed=s,record=60,policy=pol); D.append(g.veh_sec/max(g.cum_exit,1))
    print(tag or 'v1','lam_b %.3f'%np.mean(L),np.round(L,3),'delay %.0f'%np.mean(D),flush=True)

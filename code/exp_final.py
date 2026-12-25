import numpy as np, pickle, sys, os
from run_one import run
from gridsim import Grid
TUNED={'FT':dict(green=30),'MP':dict(min_green=30),'MPC':dict(xcr=0.30),'AIF':dict(xcr=0.24)}
def marl_policy():
    import __main__, marl
    from marl import make_policy
    __main__.MLP=marl.MLP
    return make_policy(pickle.load(open(os.environ.get('MARLNET','out/marl_net.pkl'),'rb')))
def go(c,lam,T,seed,noise=1.0,incident=None,kw=None,record=60,rec_links=False):
    base='AIF' if c.startswith('AIF') else c
    k=dict(TUNED.get(base,{})); k.update(kw or {})
    pol=marl_policy() if c=='MARL' else None
    rec,g=run(base,lam,T,seed=seed,noise=noise,incident=incident,record=record,ctrl_kw=(k if c!='MARL' else None),policy=pol,rec_links=rec_links)
    out=dict(delay=g.veh_sec/max(g.cum_exit,1),exits=g.cum_exit,rejected=g.rejected/max(g.cum_demand,1))
    if rec_links: out['links']=g.link_rec
    return rec,out
T8=8*3600; ramp8=lambda t: 0.02+0.24*(t/(T8/2) if t<T8/2 else (T8-t)/(T8/2))
T3=3*3600; ramp3=lambda t: 0.12+0.18*t/T3
def F1(ctrls,tag):
    res={}
    for s in range(int(os.environ.get('NSEED','8'))):
        for c in ctrls: res[(c,s)]=go(c,ramp8,T8,s,rec_links=(s==0))
        print('F1',s,flush=True); pickle.dump(res,open(f'out/F1{tag}.pkl','wb'))
def F2(ctrls,tag):
    res={}
    for lamv in [0.10,0.14,0.17,0.20,0.23,0.26]:
        for s in range(5):
            for c in ctrls: res[(c,lamv,s)]=go(c,lambda t: lamv,7200,s)
        print('F2',lamv,flush=True); pickle.dump(res,open(f'out/F2{tag}.pkl','wb'))
def F3(ctrls,tag):
    g=Grid(); link=int(g.out_link[g.iid[(1,1)],1]); res={}
    for s in range(6):
        for c in ctrls: res[(c,s)]=go(c,lambda t: 0.14,3*3600,s,incident=(link,3600,4200),record=30)
        print('F3',s,flush=True); pickle.dump(res,open(f'out/F3{tag}.pkl','wb'))
def F4(tag):
    res={}
    V={'MP':None,'MPC':None,'AIF':None,'AIF-noamb':dict(ambiguity=False)}
    for nz in [0.0,1.0,2.0,3.0]:
        for s in range(4):
            for name,kw in V.items(): res[(name,nz,s)]=go(name,ramp3,T3,s,noise=nz,kw=kw)
        print('F4',nz,flush=True); pickle.dump(res,open(f'out/F4{tag}.pkl','wb'))
def F5(tag):
    res={}
    V={'AIF':None,'no-ambiguity':dict(ambiguity=False),'no-belief-variance':dict(uncertainty=False),'no-HO-risk':dict(ho=False),'penalty-only':dict(hard=False),'no-gating':dict(gating=False)}
    for nz in [1.0]:
        for s in range(4):
            for name,kw in V.items(): res[(name,nz,s)]=go('AIF',ramp3,T3,s,noise=nz,kw=kw)
        print('F5',nz,flush=True); pickle.dump(res,open(f'out/F5{tag}.pkl','wb'))
if __name__=='__main__':
    job=sys.argv[1]; ctrls=sys.argv[2].split(',') if len(sys.argv)>2 else None; tag=sys.argv[3] if len(sys.argv)>3 else ''
    if job in ('F1','F2','F3'): globals()[job](ctrls,tag)
    else: globals()[job](tag)

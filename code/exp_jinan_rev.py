"""Metering baselines on recorded Jinan demand. Usage: python exp_jinan_rev.py PART [CONTROLLERS]; PART = 0 or 1 (half of the runs each)"""
import sys,json,pickle,numpy as np
import exp_realdemand as X, baselines2 as B2
SEL=json.load(open('out/selected_rev.json')); old=X.make_ctrl
X.make_ctrl=lambda n,g,B: B2.CLS[n](g,B,**SEL[n]) if n in B2.CLS else old(n,g,B)
kmax={'Jinan':2.6,'Jinan2500':3.0,'Jinan2000':3.8}; R={}; Th=4*3600; p=int(sys.argv[1]); q=0; CT=sys.argv[2].split(',') if len(sys.argv)>2 else ['MPCabs','PIMP']; TAG='cc' if CT==['CCMPC'] else ''
for ds in kmax:
    for n in CT:
        for s in range(6):
            q+=1
            if q%2!=p: continue
            kap=lambda t: .5+(kmax[ds]-.5)*(t/Th if t<Th else max(0.,(2*Th-t)/Th)); rec,m=X.run(n,ds,kap,2*Th,seed=200+s); R[(ds,n,s)]=(rec,m); print(ds,n,s,rec[:,2].max(),m,flush=True); pickle.dump(R,open(f'out/rev_jinan{TAG}{p}.pkl','wb'))

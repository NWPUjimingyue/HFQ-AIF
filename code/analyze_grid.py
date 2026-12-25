import numpy as np, pickle, os
def smooth(y,w=5): 
    k=np.ones(w)/w; return np.convolve(y,k,mode='same')
def ramp_metrics(rec, thr=0.45, T=8*3600):
    t=rec[:,0]; lam=rec[:,1]; dens=smooth(rec[:,2],5); flow=rec[:,3]
    up=t<=T/2; dn=~up
    iu=np.where(up&(dens>thr))[0]; lam_b=lam[iu[0]] if len(iu) else np.nan     # nan = never broke on ramp-up
    jd=np.where(dn&(dens>thr))[0]; lam_r=lam[jd[-1]] if len(jd) else np.nan    # last congested load on ramp-down
    # throughput while demand above 0.20 on the up ramp
    sel=up&(lam>=0.20); f_hi=flow[sel].mean()
    return dict(lam_b=lam_b, lam_r=lam_r, f_hi=f_hi, grid=rec[:,5].mean(), clus=rec[:,6].mean(), maxclus=rec[:,6].max())
if __name__=='__main__':
    for fn in ['E1_a','E1_m']:
        if not os.path.exists(f'out/{fn}.pkl'): continue
        r=pickle.load(open(f'out/{fn}.pkl','rb'))
        ctrls=sorted(set(k[0] for k in r))
        for c in ctrls:
            M=[ramp_metrics(r[k][0]) for k in r if k[0]==c]; S=[r[k][1] for k in r if k[0]==c]
            lb=np.array([m['lam_b'] for m in M]); lr=np.array([m['lam_r'] for m in M])
            print(f"{c:5s} n={len(M)} lam_break={np.nanmean(lb):.3f}±{np.nanstd(lb):.3f} (never:{np.isnan(lb).sum()}) lam_rec={np.nanmean(lr):.3f}±{np.nanstd(lr):.3f} "
                  f"flow@>0.2={np.mean([m['f_hi'] for m in M]):.0f} delay={np.mean([s['delay'] for s in S]):.0f} exits={np.mean([s['exits'] for s in S]):.0f} rej={np.mean([s['rejected'] for s in S]):.3f} grid={np.mean([m['grid'] for m in M]):.2f} clus={np.mean([m['clus'] for m in M]):.1f}")

"""Recovery metrics of the incident test (link closed from 3600 s to 4200 s; recovery time counted from the reopening,
5-min mean density back to within 0.05 of its value before the closure)."""
import numpy as np, pickle
def inc_metrics(rec):
    t=rec[:,0]; d=rec[:,2]; cl=rec[:,6]; fl=rec[:,3]
    pre=d[(t>2400)&(t<=3600)].mean(); post=(t>4200)
    k=int(round(300/(t[1]-t[0]))); ds=np.convolve(d,np.ones(k)/k,mode='same')
    idx=np.where(post&(ds<=pre+0.05))[0]; trec=(t[idx[0]]-4200) if len(idx) else np.nan
    return dict(pre=pre,peakclus=cl[(t>3600)].max(),trec=trec,broken=d[-20:].mean()>0.45,flow_post=fl[post].mean(),dens_end=d[-20:].mean())

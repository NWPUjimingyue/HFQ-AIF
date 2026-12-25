import numpy as np, pickle, itertools
from gridsim import Grid
R=pickle.load(open('out/E6b.pkl','rb')); g=Grid(); rng=np.random.default_rng(1)
cells=list(itertools.product([0,1],repeat=3))
def contrasts(Y,Bj,Bk,Bl):
    M={c:Y[(Bj==c[0])&(Bk==c[1])&(Bl==c[2])] for c in cells}
    if min(len(v) for v in M.values())<15: return None
    m={c:v.mean() for c,v in M.items()}
    d3=sum((-1)**(3-sum(c))*m[c] for c in cells)
    # (k,l) interaction conditional on j spilled vs not
    dkl1=m[(1,1,1)]-m[(1,1,0)]-m[(1,0,1)]+m[(1,0,0)]
    dkl0=m[(0,1,1)]-m[(0,1,0)]-m[(0,0,1)]+m[(0,0,0)]
    return d3,dkl1,dkl0,m
out={}
for key in sorted(set(k[:2] for k in R)):
    Ns=[];SVs=[]
    for k in R:
        if k[:2]==key: Ns.append(R[k][0][:-1]); SVs.append(R[k][1][1:])
    Nn=np.concatenate(Ns); SV=np.concatenate(SVs); Q=g.Q; B=(Nn>=0.8*Q).astype(int)
    for name in ['cycle','random']:
        D=[]
        trip=[]
        for cyc in g.cycles:
            for q in range(4):
                i=cyc[q]; j,kk,l=cyc[(q+1)%4],cyc[(q+2)%4],cyc[(q+3)%4]
                if name=='random':
                    others=[x for x in g.internal if x not in cyc]; j=cyc[(q+1)%4]; kk,l=rng.choice(others,2,replace=False)
                trip.append((i,j,kk,l))
        for (i,j,kk,l) in trip:
            sel=Nn[:,i]>=0.5*Q
            r=contrasts(SV[sel,i],B[sel,j],B[sel,kk],B[sel,l])
            if r: D.append(r[:3])
        D=np.array(D)
        # bootstrap CI over focal links
        bs=[D[rng.integers(0,len(D),len(D))].mean(0) for _ in range(2000)]; lo,hi=np.percentile(bs,[2.5,97.5],axis=0)
        out[(key,name)]=(D,lo,hi)
        print(key,name,'n=',len(D),'mean d3=%.3f [%.3f,%.3f]'%(D[:,0].mean(),lo[0],hi[0]),' d_kl|j=1: %.3f [%.3f,%.3f]'%(D[:,1].mean(),lo[1],hi[1]),' d_kl|j=0: %.3f [%.3f,%.3f]'%(D[:,2].mean(),lo[2],hi[2]))
pickle.dump(out,open('out/E6b_contr.pkl','wb'))

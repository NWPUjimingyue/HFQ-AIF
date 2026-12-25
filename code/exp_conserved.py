"""Robustness of the HO/PW/OR ordering when a share eta of the arrivals is fed by upstream discharge (flow-consistent routing; the system is then no longer cooperative)."""
import numpy as np, pickle
from hgcore import *
def fold(eta,P):
    x=np.linspace(1e-4,.7,20000); f=phi(x,P); c=1-P.alpha*f-P.beta*f**2; ps=psi(x,P); F=s(x,P)*c*(1-eta*ps)/((1-eta)*ps)
    i=np.where(np.diff(F)<0)[0][0]; return F[i],x[i]
def rhs(net,x,rho,mode,eta):
    P=net.P
    if mode=='OR':
        f=phi(x,P)**2; t=net.tri; g=f[t]; o=np.stack([1-np.sqrt((1-g[:,1])*(1-g[:,2])),1-np.sqrt((1-g[:,0])*(1-g[:,2])),1-np.sqrt((1-g[:,0])*(1-g[:,1]))],1)
        B=np.bincount(t.ravel(),weights=o.ravel(),minlength=net.N)/net.k; Bp=(net.A@phi(x,P))/net.d
    else: B,Bp=net.blocking(x,mode)
    out=s(x,P)*(1-P.alpha*Bp-P.beta*B)
    return psi(x,P)*((1-eta)*rho+eta*(net.A@out)/net.d)-out
def seedthr(net,rho,mode,eta,x0,rng,reps=3,tc=3.0,T=400,dt=.05):
    N=net.N
    for n in range(20,501,20):
        k=0
        for _ in range(reps):
            x=np.full(N,x0); idx=rng.choice(N,n,replace=False)
            for i in range(int(T/dt)):
                if i*dt<tc: x[idx]=1.
                x=np.clip(x+dt*rhs(net,x,rho,mode,eta),0,1)
                if i%200==0 and (x>.7).mean()>.9: break
            k+=(x>.7).mean()>.5
        if k>reps/2: return n/N
    return np.nan
if __name__=='__main__':
    P=Params(alpha=.1,beta=.8); rng=np.random.default_rng(0); N=1000; tri=clique_hypergraph(N); tri=rewire(tri,20000,rng); net=Net(N,tri,random_regular_pairs(N,4,rng),P); print('T',overlap_T(tri,N)[0])
    R={}
    for eta in ([float(a) for a in __import__('sys').argv[1:]] or (0,.15,.3,.45,.6)):
        rp,xp=fold(eta,P); rho=.92*rp
        x=0.
        for _ in range(40000):
            f=phi(x,P); o=s(x,P)*(1-.1*f-.8*f*f); x=min(max(x+.05*(psi(x,P)*((1-eta)*rho+eta*o)-o),0),1)
        R[eta]=dict(fold=rp,x=xp,thr={m:seedthr(net,rho,m,eta,float(x),np.random.default_rng(1)) for m in ('HO','PW','OR')}); print(eta,R[eta],flush=True)
    pickle.dump(R,open('out/rev_conserved_%s.pkl'%'_'.join(map(str,R)),'wb'))

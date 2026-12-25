import numpy as np, sys, time, pickle
from hgcore import *
from scipy.integrate import solve_ivp
def build(N, frac, seed):
    rng=np.random.default_rng(seed); tri0=clique_hypergraph(N,5)
    tri=rewire(tri0,int(frac*len(tri0)),rng) if frac>0 else tri0
    pairs=random_regular_pairs(N,4,rng); return tri,pairs,rng
def sweep(net, mode, rhos, x0, rng, hold=30, dt=0.05, Q=None, thr=0.7):
    N=net.N; x=np.full(N,x0) if np.isscalar(x0) else x0.copy(); out=[]
    for r in rhos:
        if Q is None:   # deterministic ODE (Euler, small step)
            for _ in range(int(hold/dt)):
                d,_,_=net.rhs(x,r,mode); x=np.clip(x+dt*d,0,1)
            out.append((r,x.mean(),(x>thr).mean()))
        else:
            t,X,Th=simulate_stoch(net,lambda t: r,x,hold,dt=dt,mode=mode,rng=rng)
            x=X[-1]; out.append((r,X[-10:].mean(),(X[-10:]>thr).mean()))
    return np.array(out)
def H1():
    res={}
    rhos=np.round(np.arange(0.40,0.951,0.01),3)
    for Q in [None,200,50,20]:
        for mode in ['HO','PW']:
            reps=1 if Q is None else 3
            for rep in range(reps):
                tri,pairs,rng=build(1000,3.0,100+rep)
                P=Params(alpha=0.1,beta=0.8,Q=Q if Q else 20); net=Net(1000,tri,pairs,P)
                t0=time.time()
                fw=sweep(net,mode,rhos,0.05,rng,Q=Q); bw=sweep(net,mode,rhos[::-1],0.95,rng,Q=Q)[::-1]
                res[(Q,mode,rep)]=(fw,bw); print('H1',Q,mode,rep,round(time.time()-t0,1),flush=True)
    pickle.dump(res,open('out/H1.pkl','wb'))
def H1b():
    """seeded-jam test (comparison theorem): clamp a random seed set at x=1 for 20 units, then release"""
    res={}
    tri,pairs,rng=build(1000,3.0,7)
    for Q in [200]:
        for mode in ['HO','PW']:
            P=Params(alpha=0.1,beta=0.8,Q=Q); net=Net(1000,tri,pairs,P)
            for rho in [0.70,0.78]:
                for ns in [5,10,20,40,80,160,320]:
                    finals=[]
                    for rep in range(4):
                        r2=np.random.default_rng(rep*31+ns); idx=r2.choice(1000,ns,replace=False)
                        # equilibrate free state
                        t,X,_=simulate_stoch(net,lambda t: rho,np.full(1000,0.1),20,mode=mode,rng=r2)
                        t,X,_=simulate_stoch(net,lambda t: rho,X[-1],60,mode=mode,rng=r2,clamp=(idx,1.0,20))
                        xf=X[-5:].mean(0); nonseed=np.setdiff1d(np.arange(1000),idx)
                        finals.append((xf[nonseed]>0.7).mean())
                    res[(mode,rho,ns)]=finals; print('H1b',mode,rho,ns,np.round(np.mean(finals),3),flush=True)
    pickle.dump(res,open('out/H1b.pkl','wb'))
def H2():
    res={}; fracs=[0.0,0.05,0.1,0.2,0.4,0.8,3.0]
    rhos=np.round(np.arange(0.50,0.901,0.01),3)
    for frac in fracs:
        for rep in range(3):
            tri,pairs,rng=build(1000,frac,200+rep); T=overlap_T(tri,1000)[0]
            P=Params(alpha=0.1,beta=0.8,Q=20); net=Net(1000,tri,pairs,P)
            fw=sweep(net,'HO',rhos,0.05,rng,Q=20); bw=sweep(net,'HO',rhos[::-1],0.95,rng,Q=20)[::-1]
            # free-flow stationary covariance of co-members at rho=0.70
            t,X,_=simulate_stoch(net,lambda t: 0.70,np.full(1000,0.1),400,mode='HO',rng=rng,record_every=1.0)
            Xs=X[50:]; f=phi(Xs,P)
            a,b,c=tri[:,0],tri[:,1],tri[:,2]
            Ef=f.mean(0); prod=(f[:,a]*f[:,b]).mean(0); cov=(prod-Ef[a]*Ef[b])
            ratio=np.mean([(f[:,a]*f[:,b]).mean(), (f[:,a]*f[:,c]).mean(), (f[:,b]*f[:,c]).mean()])/np.mean([(Ef[a]*Ef[b]).mean(),(Ef[a]*Ef[c]).mean(),(Ef[b]*Ef[c]).mean()])
            corrx=np.mean([np.corrcoef(Xs[:,i],Xs[:,j])[0,1] for i,j in zip(a[:300],b[:300])])
            # spectral: co-membership matrix W
            W=np.zeros((1000,1000))
            for t3 in tri:
                for i in t3:
                    for j in t3:
                        if i!=j: W[i,j]+=1
            ev=np.linalg.eigvalsh(W); spec_mass=(ev[:-1]**2).mean(); wbar=(W**2).sum()/W.sum()
            res[(frac,rep)]=dict(T=T,fw=fw,bw=bw,ratio=ratio,corrx=corrx,cov=cov.mean(),spec=spec_mass,wbar=wbar,l2=ev[-2])
            print('H2',frac,rep,'T=%.3f'%T,'ratio=%.3f'%ratio,'corr=%.3f'%corrx,'wbar=%.2f'%wbar,'spec=%.2f'%spec_mass,flush=True)
    pickle.dump(res,open('out/H2.pkl','wb'))
def H3():
    res={}
    Ms={250:16,500:12,1000:8,2000:5,4000:3}
    for beta,rhos in [(0.8,np.round(np.arange(0.66,0.881,0.005),3)),(0.3,np.round(np.arange(0.70,1.001,0.01),3))]:
        for N,M in Ms.items():
            for rep in range(M):
                tri,pairs,rng=build(N,3.0,300+rep); P=Params(alpha=0.1,beta=beta,Q=20); net=Net(N,tri,pairs,P)
                fw=sweep(net,'HO',rhos,0.05,rng,Q=20,hold=20)
                res[(beta,N,rep)]=fw
            print('H3',beta,N,flush=True)
    # metastable lifetime at fixed rho
    life={}
    for N,M in [(250,12),(500,12),(1000,10),(2000,8),(4000,6)]:
        for rho in [0.74,0.76]:
            L=[]
            for rep in range(M):
                tri,pairs,rng=build(N,3.0,500+rep); P=Params(alpha=0.1,beta=0.8,Q=20); net=Net(N,tri,pairs,P)
                x=np.full(N,0.05); tt=0.0; Tmax=1500
                while tt<Tmax:
                    t,X,_=simulate_stoch(net,lambda t: rho,x,10,rng=rng,mode='HO'); x=X[-1]; tt+=10
                    if (x>0.7).mean()>0.5: break
                L.append(tt)
            life[(N,rho)]=L; print('life',N,rho,np.mean(L),flush=True)
    pickle.dump((res,life),open('out/H3.pkl','wb'))
def H1c():
    res={}
    tri,pairs,rng=build(1000,3.0,7)
    P=Params(alpha=0.1,beta=0.8,Q=200)
    for mode in ['HO','PW']:
        net=Net(1000,tri,pairs,P)
        for rho in [0.70,0.78]:
            for ns in [40,60,80,100,120,140,160,200,240,280,320]:
                finals=[]
                for rep in range(4):
                    r2=np.random.default_rng(rep*31+ns+7); idx=r2.choice(1000,ns,replace=False)
                    t,X,_=simulate_stoch(net,lambda t: rho,np.full(1000,0.1),20,mode=mode,rng=r2)
                    t,X,_=simulate_stoch(net,lambda t: rho,X[-1],60,mode=mode,rng=r2,clamp=(idx,1.0,20))
                    xf=X[-5:].mean(0); nonseed=np.setdiff1d(np.arange(1000),idx); finals.append((xf[nonseed]>0.7).mean())
                res[(mode,rho,ns)]=finals; print('H1c',mode,rho,ns,np.round(np.mean(finals),3),flush=True)
    pickle.dump(res,open('out/H1c.pkl','wb'))

if __name__=='__main__':
    for a in sys.argv[1:]: globals()[a]()

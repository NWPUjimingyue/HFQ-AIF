import numpy as np, pickle, time
from exp_hyper import build, sweep
from hgcore import *
res={}; life={}
Ms={250:10,500:8,1000:6,2000:4,4000:3}
for beta,rhos,Mf in [(0.8,np.round(np.arange(0.70,0.861,0.005),3),1.0),(0.15,np.round(np.arange(0.75,1.051,0.01),3),0.4)]:
    for N,M in Ms.items():
        for rep in range(max(2,int(M*Mf))):
            tri,pairs,rng=build(N,3.0,300+rep); P=Params(alpha=0.1,beta=beta,Q=20); net=Net(N,tri,pairs,P)
            res[(beta,N,rep)]=sweep(net,'HO',rhos,0.05,rng,Q=20,hold=20)
        print('FSS',beta,N,flush=True)
        pickle.dump((res,life),open('out/H3.pkl','wb'))
for N,M in [(250,8),(500,8),(1000,8),(2000,6)]:
    L=[]
    for rep in range(M):
        tri,pairs,rng=build(N,3.0,500+rep); P=Params(alpha=0.1,beta=0.8,Q=20); net=Net(N,tri,pairs,P)
        x=np.full(N,0.05); tt=0.0; Tmax=600
        while tt<Tmax:
            t,X,_=simulate_stoch(net,lambda t: 0.785,x,5,rng=rng,mode='HO'); x=X[-1]; tt+=5
            if (x>0.7).mean()>0.5: break
        L.append(tt)
    life[N]=L; print('life',N,np.mean(L),L,flush=True)
    pickle.dump((res,life),open('out/H3.pkl','wb'))

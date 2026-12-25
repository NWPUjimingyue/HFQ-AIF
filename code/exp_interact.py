"""Test for higher-order blocking in the vehicle-level grid. For every full link i of a block cycle, the discharge over the next 60 s is regressed on
the full/not-full states of the other three members (downstream order), with and without interactions. Usage: python exp_interact.py"""
import numpy as np, pickle
from gridsim import Grid
from controllers import FixedTime, Beliefs, DT
rows=[]
for sd in range(300,308):
    g=Grid(seed=sd); B=Beliefs(g,1.0); ct=FixedTime(g,B,green=30); H=60; S=[];Dn=[];cum=np.zeros(g.L); served=np.zeros(g.L)
    for t in range(3*3600):
        if t%DT==0: ct.decide(t)
        b=g.n.copy(); a0=g.arrived.copy(); g.step(0.215 if t<7200 else 0.13)
        cum+=b+(g.arrived-a0)-g.n
        if t%10==9: S.append(g.n>=0.85*g.Q); Dn.append(cum.copy())
    S=np.array(S);Dn=np.array(Dn);h=H//10
    for t in range(60,len(S)-h,6):
        for ci,c in enumerate(g.cycles):
            for q in range(4):
                i=c[q]
                if S[t,i]:
                    o=S[t,[c[(q+1)%4],c[(q+2)%4],c[(q+3)%4]]].astype(int); rows.append((sd,*o,Dn[t+h,i]-Dn[t,i],S[t+h,i]))
R=np.array(rows,float); pickle.dump(R,open('out/rev_interact.pkl','wb')); print(len(R))
sd=R[:,0];X1=np.c_[np.ones(len(R)),R[:,1:4]];X2=np.c_[X1,R[:,1]*R[:,2],R[:,1]*R[:,3],R[:,2]*R[:,3]];X3=np.c_[X2,R[:,1]*R[:,2]*R[:,3]]
for nm,y in (('discharge veh/min',R[:,4]),('still full after 60 s',R[:,5])):
    print(nm)
    for k in range(8):
        o=[k>>2&1,k>>1&1,k&1]; m=(R[:,1:4]==o).all(1); print(o,m.sum(),round(y[m].mean(),3))
    b=np.linalg.lstsq(X3,y,rcond=None)[0]; bs=[np.linalg.lstsq(X3[sd!=s],y[sd!=s],rcond=None)[0] for s in np.unique(sd)]; n=len(bs)
    se=np.sqrt((n-1)/n*((np.array(bs)-np.mean(bs,0))**2).sum(0)); print('coef',b.round(3)); print('jackknife se',se.round(3))
    for nmx,X in (('additive',X1),('pair',X2),('triple',X3)):
        e=0
        for s in np.unique(sd): w=np.linalg.lstsq(X[sd!=s],y[sd!=s],rcond=None)[0]; e+=((y[sd==s]-X[sd==s]@w)**2).sum()
        print(nmx,'cv mse',round(e/len(y),5))
    ba=np.linalg.lstsq(X1[R[:,1:4].sum(1)<=1],y[R[:,1:4].sum(1)<=1],rcond=None)[0]; print('all-full predicted by additive extrapolation',round(ba.sum(),3))

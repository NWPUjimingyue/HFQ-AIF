"""Parameter-shared independent double-DQN (numpy) for the grid; same feasible-action masks as the planners."""
import numpy as np, time, pickle
from gridsim import Grid
from controllers import Base, Beliefs, DT, GREEN
class MLP:
    def __init__(self, sizes, rng):
        self.W=[rng.normal(0,np.sqrt(2/a),(a,b)) for a,b in zip(sizes[:-1],sizes[1:])]; self.b=[np.zeros(b) for b in sizes[1:]]
        self.m=[np.zeros_like(w) for w in self.W+self.b]; self.v=[np.zeros_like(w) for w in self.W+self.b]; self.t=0
    def forward(self,x):
        hs=[x]
        for i,(W,b) in enumerate(zip(self.W,self.b)):
            x=x@W+b
            if i<len(self.W)-1: x=np.maximum(x,0)
            hs.append(x)
        return x,hs
    def __call__(self,x): return self.forward(x)[0]
    def step(self,x,a,target,lr=1e-3):
        q,hs=self.forward(x); n=len(x); grad=np.zeros_like(q)
        diff=q[np.arange(n),a]-target; d=np.clip(diff,-1,1)   # Huber
        grad[np.arange(n),a]=d/n
        gW=[];gb=[]; g=grad
        for i in range(len(self.W)-1,-1,-1):
            gW.insert(0,hs[i].T@g); gb.insert(0,g.sum(0))
            if i>0: g=(g@self.W[i].T)*(hs[i]>0)
        self.t+=1; params=self.W+self.b; grads=gW+gb
        for j,(p,gg) in enumerate(zip(params,grads)):
            self.m[j]=0.9*self.m[j]+0.1*gg; self.v[j]=0.999*self.v[j]+0.001*gg*gg
            mh=self.m[j]/(1-0.9**self.t); vh=self.v[j]/(1-0.999**self.t); p-=lr*mh/(np.sqrt(vh)+1e-8)
        return float((diff**2).mean())
    def copy_from(self,o): self.W=[w.copy() for w in o.W]; self.b=[b.copy() for b in o.b]

def obs_vec(ctrl,k):
    g,B=ctrl.g,ctrl.B; Q=g.Q; ins=g.in_link[k]; outs=g.out_link[k]
    xi=B.mu[ins]/Q; xo=np.array([B.mu[l]/Q if l>=0 else 0.0 for l in outs])
    xa=B.mu[g.internal].mean()/Q; ph=np.eye(2)[ctrl.last[k]]
    redns=max(ctrl.red[k,0],ctrl.red[k,2])/60; redew=max(ctrl.red[k,1],ctrl.red[k,3])/60
    edge=1.0 if ctrl.ent_of[k] else 0.0; bf=sum(g.buf[l] for l in ctrl.ent_of[k])/(10*max(1,len(ctrl.ent_of[k])))
    return np.r_[xi,xo,xa,ph,redns,redew,edge,bf,ctrl.closed[k]/3]

import os
PRESS=os.environ.get('PRESS','0')=='1'
class MARL(Base):
    name='MARL'
    def __init__(self,g,B,net=None,eps=0.0):
        super().__init__(g,B); self.net=net; self.eps=eps; self.phase_only=PRESS
    def mask(self,k):
        m=np.zeros(4,bool); ph=self.feasible(k); gates=self.gate_feasible(k)
        for a in range(4):
            if (a%2) in ph and (1 if a<2 else 0) in gates and not (self.phase_only and a>=2): m[a]=True
        return m
    def decide(self,t):
        g=self.g; self.cache=[]
        X=np.array([obs_vec(self,k) for k in range(len(g.I))]); Qv=self.net(X)
        for k in range(len(g.I)):
            m=self.mask(k)
            if g.rng.random()<self.eps: a=int(g.rng.choice(np.where(m)[0]))
            else: a=int(np.argmax(np.where(m,Qv[k],-1e9)))
            self.apply(k,a%2,gate=int(a<2)); self.cache.append((X[k],a,m))

def make_policy(net): return lambda g,B: MARL(g,B,net=net,eps=0.0)

def train(episodes=40,seed=0,noise=1.0,T=3*3600,log=True):
    rng=np.random.default_rng(seed); net=MLP([16,64,64,4],rng); tgt=MLP([16,64,64,4],rng); tgt.copy_from(net)
    cap=150000; Xb=np.zeros((cap,16)); Ab=np.zeros(cap,int); Rb=np.zeros(cap); X2=np.zeros((cap,16)); M2=np.zeros((cap,4),bool); ptr=0; full=False
    upd=0; t0=time.time(); hist=[]
    for ep in range(episodes):
        g=Grid(seed=1000+ep); B=Beliefs(g,noise); eps=max(0.05,1.0-ep/(0.6*episodes))
        ctrl=MARL(g,B,net=net,eps=eps); peak=rng.uniform(0.14,0.28); lo=0.04
        lam=lambda t: lo+(peak-lo)*(t/(T/2) if t<T/2 else (T-t)/(T/2))
        prev=None; ex0=0; R_ep=0
        for t in range(T):
            if t%DT==0:
                o,_=g.observe(noise); B.update(o)
                served=np.array([sum(g.served[g.in_link[k]]) for k in range(len(g.I))]) if False else None
                if prev is not None:
                    exits=(g.cum_exit-ex0)/(len(g.I)*g.sat*DT); ex0=g.cum_exit
                    Xn=np.array([obs_vec(ctrl,k) for k in range(len(g.I))])
                    for k in range(len(g.I)):
                        x0,a,_=prev[k]
                        occ=(g.n[g.in_link[k]].sum()+sum(g.n[l] for l in g.out_link[k] if l>=0))/(8*g.Q)
                        xa=g.n[g.internal].mean()/g.Q
                        if PRESS:
                            pin=g.n[g.in_link[k]].sum(); pout=sum(g.n[l] for l in g.out_link[k] if l>=0)
                            r=-abs(pin-pout)/(4*g.Q)-0.5*(g.box[k] is not None)
                        else:
                            r=2.0*exits-0.5*occ-0.5*(g.box[k] is not None)-6.0*max(0.0,xa-0.30)
                        Xb[ptr]=x0; Ab[ptr]=a; Rb[ptr]=r; X2[ptr]=Xn[k]; M2[ptr]=ctrl.mask(k); ptr=(ptr+1)%cap; full=full or ptr==0; R_ep+=r
                    n=cap if full else ptr
                    if n>2000:
                        for _ in range(2):
                            idx=rng.integers(0,n,128)
                            q2=net(X2[idx]); a2=np.argmax(np.where(M2[idx],q2,-1e9),1); qt=tgt(X2[idx])[np.arange(128),a2]
                            net.step(Xb[idx],Ab[idx],Rb[idx]+(0.95 if PRESS else 0.98)*qt,lr=5e-4); upd+=1
                            if upd%1000==0: tgt.copy_from(net)
                ctrl.decide(t); prev=ctrl.cache
            g.step(lam(t))
        hist.append((ep,peak,R_ep,g.cum_exit))
        if log: print(f"ep {ep} eps={eps:.2f} peak={peak:.3f} R={R_ep:.0f} exits={g.cum_exit} dens_end={g.n[g.internal].mean()/g.Q:.2f} t={time.time()-t0:.0f}s",flush=True)
    return net,hist
if __name__=='__main__':
    net,hist=train(episodes=int(__import__("sys").argv[1]) if len(__import__("sys").argv)>1 else 40)
    import sys as _s; tag=_s.argv[2] if len(_s.argv)>2 else ''
    pickle.dump(net,open(f'out/marl_net{tag}.pkl','wb')); pickle.dump(hist,open(f'out/marl_hist{tag}.pkl','wb'))

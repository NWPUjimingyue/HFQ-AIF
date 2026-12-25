import numpy as np, pickle
from exp_hyper import build
from hgcore import *
P=Params(alpha=0.1,beta=0.8,Q=20); rho=0.70
th,p,h,ka,al,be=P.th,P.p,P.h,P.ka,P.alpha,P.beta
xx=np.linspace(1e-4,0.6,200000)
f=lambda x: x**h/(x**h+ka**h)
F=(1-al*f(xx)-be*f(xx)**2)*(xx/(xx+th))/(1-xx**p); x=xx[np.argmax(F>=rho)]
df=lambda x:(f(x+1e-6)-f(x-1e-6))/2e-6
s=x/(x+th); sp=th/(x+th)**2; cb=1-al*f(x)-be*f(x)**2
a=sp*cb-rho*(-p*x**(p-1))-s*(al*df(x)+2*be*f(x)*df(x))  # diagonal decay incl. self-terms? (no self-coupling in model) 
a=sp*cb+rho*p*x**(p-1)
bP=al*s*df(x); bH=be*s*df(x)*f(x)
print('x*',x,'a',a,'bP',bP,'bH',bH)
out={}
for frac in [0.0,0.05,0.1,0.2,0.4,0.8,3.0]:
    cs=[]
    for rep in range(3):
        tri,pairs,rng=build(1000,frac,200+rep)
        W=np.zeros((1000,1000))
        for t3 in tri:
            for i in t3:
                for j in t3:
                    if i!=j: W[i,j]+=1
        A=np.zeros((1000,1000)); A[pairs[:,0],pairs[:,1]]=1; A[pairs[:,1],pairs[:,0]]=1
        k=W.sum(1)/2; d=A.sum(1)
        K=bP*A/d[:,None]+bH*W/k[:,None]
        M=a*np.eye(1000)-K; S=np.linalg.inv(M)   # Sigma ∝ (aI-K)^{-1}
        dg=np.sqrt(np.diag(S)); Cn=S/np.outer(dg,dg)
        a_,b_=tri[:,0],tri[:,1]; cs.append(Cn[a_,b_].mean())
    out[frac]=np.mean(cs); print(frac,np.round(cs,4))
pickle.dump(out,open('out/lna_corr.pkl','wb'))

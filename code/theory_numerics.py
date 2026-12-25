import numpy as np, itertools, json
from scipy.optimize import linprog, brentq
from scipy.integrate import solve_ivp
from numpy.polynomial.hermite_e import hermegauss
th,p,h,ka = 0.05,4,4,0.5
xx = np.linspace(1e-5, 0.99995, 300001)
def phi(x): x=np.clip(x,0,1); return x**h/(x**h+ka**h)
def dphi(x): return h*x**(h-1)*ka**h/(x**h+ka**h)**2
def s(x): return x/(x+th)
def psi(x): return 1-np.clip(x,0,1)**p
def cbar(x,al,be,m): f=phi(x); return 1-al*f-be*f**m
def F(x,al,be,m): return s(x)*cbar(x,al,be,m)/psi(x)
def folds(al,be,m,xg=xx):
    f=F(xg,al,be,m); d=np.diff(f); idx=np.where(np.sign(d[1:])!=np.sign(d[:-1]))[0]+1
    return [(xg[i],f[i]) for i in idx]
def roots(al,be,m,rho):
    f=F(xx,al,be,m)-rho; idx=np.where(np.sign(f[1:])!=np.sign(f[:-1]))[0]
    return np.array([xx[i] - f[i]*(xx[i+1]-xx[i])/(f[i+1]-f[i]) for i in idx])
out={}
# ---- (1) bifurcation diagrams for orders m=1..4 at beta=0.8, alpha=0
rh=np.linspace(0.2,1.2,1001); diag={}
for m in [1,2,3,4]:
    fx=F(xx,0,0.8,m); d=np.gradient(fx,xx); diag[m]=dict(x=xx[::300],F=fx[::300],stable=(d>0)[::300])
out['diag']=diag
# ---- (2) phase diagram (beta, rho): fold loci
betas=np.linspace(0.02,0.99,195); ph={}
for m in [1,2,3,4]:
    rp=[];rm=[];W=[];D=[]
    for b in betas:
        fo=folds(0,b,m)
        if len(fo)>=2:
            r1,r2=fo[0][1],fo[1][1]; xs=roots(0,b,m,r1-1e-7); xf,xj=xs[0],xs[-1]
            rp.append(r1);rm.append(r2);W.append(r1-r2); D.append(s(xf)*cbar(xf,0,b,m)-s(xj)*cbar(xj,0,b,m))
        else:
            rp.append(np.nan);rm.append(np.nan);W.append(0.0);D.append(0.0)
    ph[m]=dict(beta=betas,rp=np.array(rp),rm=np.array(rm),W=np.array(W),D=np.array(D))
    bc=betas[np.where(np.array(W)>0)[0][0]]
    print('m',m,'beta_c ~',round(bc,3))
out['phase']=ph
# precise cusp: beta_c via bisection on existence of folds
def beta_c(m,al=0.0):
    lo,hi=0.0,0.999
    if len(folds(al,hi,m))<2: return np.nan
    for _ in range(45):
        mid=(lo+hi)/2
        if len(folds(al,mid,m))>=2: hi=mid
        else: lo=mid
    fo=folds(al,hi,m); return hi, fo[0][0], fo[0][1]
bc={m:beta_c(m) for m in [1,2,3,4,5,6]}
print('cusps (beta_c,x_c,rho_c):',{m:tuple(np.round(v,4)) if not np.isscalar(v) else v for m,v in bc.items()})
out['cusp']=bc
# ---- (3) bounds on rho_+: Lambda vs R
def Lam(x,al,be,m): f=phi(x); return x*(al*dphi(x)+m*be*f**(m-1)*dphi(x))/cbar(x,al,be,m)
def R(x): return th/(x+th)+p*x**p/(1-x**p)
def bounds(al,be,m):
    # Upper envelope of Lambda: x phi' = h phi (1-phi) <= h phi ; cbar >= 1-al-be
    f=phi(xx); U=(al*h*f+m*be*h*f**m)/(1-al-be); L=(al*h*f*(1-f)+m*be*h*f**m*(1-f))  # cbar<=1
    Rx=R(xx)
    iU=np.argmax(U>=Rx) ; iL=np.argmax(L>=Rx)
    lb=F(xx[iU],al,be,m)
    # upper bound: rho_+ <= max_{x<=x_L} F where x_L first crossing of lower envelope L
    ub=np.max(F(xx[:iL+1],al,be,m)) if L.max()>=Rx.min() and np.any(L>=Rx) else np.nan
    return lb,ub
bt={}
for m in [1,2,3]:
    arr=[]
    for b in np.linspace(0.3,0.95,14):
        fo=folds(0,b,m); ex=fo[0][1] if len(fo)>=2 else np.nan
        lb,ub=bounds(0,b,m); arr.append((b,lb,ex,ub))
    bt[m]=np.array(arr); print('bounds m',m,np.round(bt[m],3)[::4])
out['bounds']=bt
# ---- (4) critical slowing down & ghost (ODE, m=2, beta=0.8, alpha=0.1)
al,be,m=0.1,0.8,2
fo=folds(al,be,m); xp,rp=fo[0]; xm,rm=fo[1]
d2=np.gradient(np.gradient(F(xx,al,be,m),xx),xx); F2=d2[np.searchsorted(xx,xp)]
print('alpha=0.1 beta=0.8 m=2 folds',fo,' F2',F2)
def rhs(t,x,rho): return rho*psi(x)-s(x)*cbar(x,al,be,m)
eps=np.logspace(-4,-1,13); tau=[]; tg=[]
for e in eps:
    rho=rp-e; xs=roots(al,be,m,rho)[0]
    lam=(rho*(-p*xs**(p-1))- (s(xs+1e-7)*cbar(xs+1e-7,al,be,m)-s(xs-1e-7)*cbar(xs-1e-7,al,be,m))/2e-7)
    tau.append(-1/lam)
    rho=rp+e
    ev=lambda t,x,rho=rho: x[0]-0.62; ev.terminal=True
    sol=solve_ivp(rhs,[0,1e5],[xp-0.05],args=(rho,),events=ev,rtol=1e-9,atol=1e-11,max_step=50)
    tg.append(sol.t_events[0][0] if len(sol.t_events[0]) else np.nan)
tau=np.array(tau); tg=np.array(tg)
pred_tau=1/(psi(xp)*np.sqrt(2*abs(F2)*eps)); pred_tg=np.pi/(psi(xp)*np.sqrt(abs(F2)*eps/2))
print('slope tau',np.polyfit(np.log(eps),np.log(tau),1)[0],' slope ghost',np.polyfit(np.log(eps[:8]),np.log(tg[:8]),1)[0])
print('tau/pred',np.round(tau/pred_tau,3)); print('tg/pred',np.round(tg/pred_tg,3))
out['csd']=dict(eps=eps,tau=tau,tg=tg,pred_tau=pred_tau,pred_tg=pred_tg,xp=xp,rp=rp,xm=xm,rm=rm,F2=F2)
# ---- (5) best pairwise approximation of prod_{j=1}^n y_j on [0,1]^n (L_inf), via LP on grid
def best_pairwise(n,G):
    g=np.linspace(0,1,G); pts=np.array(list(itertools.product(range(G),repeat=n)))
    pairs=list(itertools.combinations(range(n),2))
    nv=len(pairs)*G*G+1   # pairwise functions tabulated (absorb singletons/constant), + eps
    A=[];bvec=[]
    import scipy.sparse as sp
    rows=[];cols=[];vals=[]; rhs_=[]
    for r,pt in enumerate(pts):
        target=np.prod(g[pt])
        idxs=[pi*G*G+pt[a]*G+pt[b] for pi,(a,b) in enumerate(pairs)]
        # f - target <= eps ; target - f <= eps
        for sgn in (1,-1):
            rr=len(rhs_)
            for ii in idxs: rows.append(rr); cols.append(ii); vals.append(sgn)
            rows.append(rr); cols.append(nv-1); vals.append(-1); rhs_.append(sgn*target)
    Aub=sp.csr_matrix((vals,(rows,cols)),shape=(len(rhs_),nv))
    c=np.zeros(nv); c[-1]=1
    res=linprog(c,A_ub=Aub,b_ub=np.array(rhs_),bounds=[(None,None)]*(nv-1)+[(0,None)],method='highs')
    return res.fun
lp={}
for n,G in [(3,13),(4,9),(5,6),(6,5)]:
    e=best_pairwise(n,G); lp[n]=e; print('n',n,'G',G,'best pairwise sup-error',round(e,5),' bound 2^-n',2.0**-n)
out['lp']=lp
np.save('out/theory.npy',out,allow_pickle=True)

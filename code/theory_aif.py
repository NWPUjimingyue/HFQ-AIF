import numpy as np, pickle
from scipy.special import ndtr, ndtri, expit
th,p,h,ka,al,be,m=0.05,4,4,0.5,0.1,0.8,2
def phi(x): x=np.clip(x,0,1); return x**h/(x**h+ka**h)
def s_(x): return x/(x+th)
def psi(x): return 1-np.clip(x,0,1)**p
def cs(x): f=phi(x); return (1-al*f-be*f**m)*s_(x)
def F(x): return cs(x)/psi(x)
xx=np.linspace(1e-4,0.995,20001); Fx=F(xx); d=np.diff(Fx)
i1=np.where((d[:-1]>0)&(d[1:]<=0))[0][0]+1; i2=np.where((d[:-1]<0)&(d[1:]>=0))[0][0]+1
xp,rp,xm,rm=xx[i1],Fx[i1],xx[i2],Fx[i2]
F2=np.gradient(np.gradient(Fx,xx),xx)[i1]
print('folds',xp,rp,xm,rm,'F2',F2)
def xu(rho):   # separatrix (middle branch) for rho in (rm,rp)
    seg=(xx>xp)&(xx<xm); xs=xx[seg]; fs=Fx[seg]   # decreasing branch
    return np.interp(rho,fs[::-1],xs[::-1])
def xfree(rho):
    seg=xx<=xp; return np.interp(rho,Fx[seg],xx[seg])
Delta=0.25; omega=0.08; xcr=xp-0.015; q=1e-5
def padmit(mb,sd,rho,kind,gam=40.0):
    m1=mb+Delta*(rho*psi(mb)-cs(mb)); m0=mb-Delta*cs(mb)
    if kind=='CE': return (m1<=xcr).astype(float)
    r1=-np.log1p(-np.clip(ndtr((m1-xcr)/sd),0,1-1e-12)); r0=-np.log1p(-np.clip(ndtr((m0-xcr)/sd),0,1-1e-12))
    return expit(-gam*(r1-r0-omega))
out={}
# (a) admission curves at rho = 0.80
mb=np.linspace(0.1,0.45,700); out['mb']=mb
for sd in [0.005,0.02,0.04]:
    out[('AIF',sd)]=padmit(mb,sd,0.80,'AIF'); out[('CE',sd)]=padmit(mb,sd,0.80,'CE')
# (b) margin numeric vs closed form, rho=0.80
sds=np.linspace(0.003,0.06,40); mn=[];mf=[];mce=[]
for sd in sds:
    pa=padmit(mb,sd,0.80,'AIF'); mc=mb[np.argmax(pa<0.5)]; mn.append(xcr-mc)
    pc=padmit(mb,sd,0.80,'CE'); mce.append(xcr-mb[np.argmax(pc<0.5)])
    rho=0.80; a=Delta*rho*psi(mc); arg=a/(np.sqrt(2*np.pi)*omega*sd)
    zw_=-ndtri(1-np.exp(-omega)); mf.append(None)
zw_=-ndtri(1-np.exp(-omega)); mf=np.array(mce)+zw_*np.sqrt(sds**2+q); out['margin']=(sds,np.array(mn),mf,np.array(mce))
print('margins (sd, numeric, formula, CE):'); print(np.round(np.c_[sds,mn,mf,mce][::6],4))
# (c) eps-critical load vs belief sd (Corollary). Controllable inflow share chi, gate authority g_min:
# fully gated inflow factor g_eff = 1 - chi (1 - g_min); point of no return x_nr(rho) = x_u(rho g_eff).
sig_p=0.006; eps=0.01; z=-ndtri(eps); zw=-ndtri(1-np.exp(-omega)); chi=1/3; gmin=0.25; geff=1-chi*(1-gmin)
rhos=np.linspace(0.70,rp/geff-1e-5,6000)
def xnr(r):
    re=r*geff; out_=np.full_like(re,np.inf); sel=(re>rm)&(re<rp); out_[sel]=xu(re[sel]); out_[re>=rp]=-np.inf; return out_
XNR=xnr(rhos); XF=np.where(rhos<rp,xfree(np.minimum(rhos,rp-1e-9)),np.inf)
def thr_CE(rho):
    mg=np.linspace(0.05,0.6,3000); return np.array([mg[np.argmax(mg+Delta*(r*psi(mg)-cs(mg))>xcr)] for r in np.atleast_1d(rho)])
TCE=thr_CE(rhos)
def rho_c(xt,sig):
    haz=ndtr((xt-XNR)/sig); bad=np.where(~(haz<=eps))[0]
    return rhos[bad[0]-1] if len(bad) else rhos[-1]
bsd=np.linspace(0.0,0.12,49); rc={'none':[],'CE':[],'AIF':[]}
for b in bsd:
    sig=np.sqrt(b**2+sig_p**2)
    rc['none'].append(rp)       # no gating: free branch lost at the open-loop fold
    for name,thr in [('CE',TCE),('AIF',TCE-zw*sig)]:
        bind=XF>thr; xt=np.where(bind,thr,XF); sg=np.where(bind,sig,sig_p)
        rc[name].append(rho_c(xt,sg))
for k in rc: rc[k]=np.array(rc[k])
print('g_eff',geff,'max gated load',rp/geff,'z_omega',zw,'z_eps',z)
print('rho_c vs belief sd [sd, none, CE, AIF]'); print(np.round(np.c_[bsd,rc['none'],rc['CE'],rc['AIF']][::6],4))
rmax=rp/geff; cf=abs(F2)/(2*geff)
nfCE=rmax-cf*np.maximum(z*np.sqrt(bsd**2+sig_p**2)-(xp-xcr),0)**2
nfAIF=rmax-cf*np.maximum((z-zw)*np.sqrt(bsd**2+sig_p**2)-(xp-xcr),0)**2
print('normal form CE',np.round(nfCE[::6],4)); print('normal form AIF',np.round(nfAIF[::6],4))
haz={}
for b in [0.02,0.06]:
    sig=np.sqrt(b**2+sig_p**2)
    for name,thr in [('CE',TCE),('AIF',TCE-zw*sig)]:
        bind=XF>thr; xt=np.where(bind,thr,XF); sg=np.where(bind,sig,sig_p); haz[(name,b)]=ndtr((xt-XNR)/sg)
out['rc']=(bsd,rc,sig_p,eps,zw,geff,nfCE,nfAIF,rhos,haz)
# (d) Theorem: fold removal by logistic gates
Dfun=np.maximum(0,-np.gradient(np.log(Fx),xx)); Dmax=Dfun[(xx>0.2)&(xx<0.95)].max()
gates={}
for k in [5,15,40,120]:
    xc=xp-0.03; g=expit(k*(xc-xx)); Fg=Fx/np.maximum(g,1e-12)
    cond=np.all(k*(1-g)[(xx>0.05)&(xx<0.98)]>=Dfun[(xx>0.05)&(xx<0.98)])
    sel=(xx>0.02)&(xx<0.98)&(g>1e-9); mono=np.all(np.diff(Fg[sel])>=-1e-9)
    gates[k]=(Fg,cond,mono); print('k',k,'slope-condition',cond,'monotone',mono)
out['gates']=gates; out['Dmax']=Dmax; out['xx']=xx; out['Fx']=Fx
out['folds']=(xp,rp,xm,rm,F2); out['par']=dict(Delta=Delta,omega=omega,xcr=xcr,sig_p=sig_p,eps=eps)
print('Dmax',Dmax,' necessary precision bound pi*Dmax^2/8 =',np.pi*Dmax**2/8,' -> max belief sd',np.sqrt(8/(np.pi*Dmax**2)))
pickle.dump(out,open('out/theory_aif.pkl','wb'))

"""Real-network validation of the breakdown theory (Theorem 2, Corollary 2, Theorem 3).
Berlin inner-city networks (Transportation Networks for Research), user-equilibrium demand pattern,
conflict-area and block-cycle hyperedges. Usage: python exp_real.py det NET | stoch NET"""
import numpy as np, sys, pickle, time
from realnet import *
from hgreal import *

def build(nm, cmax=6):
    net0 = read_net(nm); v, gap = frank_wolfe(net0, 300, 1e-5); S = hfq_structure(net0, v, cycles=False)
    a, b = S['a'], S['b']; nodes = np.unique(np.r_[a, b]); nmp = {u: k for k, u in enumerate(nodes)}
    adj = [[] for _ in nodes]; lid = {}
    for i in range(S['N']): adj[nmp[a[i]]].append(nmp[b[i]]); lid[(nmp[a[i]], nmp[b[i]])] = i
    C = [[lid[(c[q], c[(q+1) % len(c)])] for q in range(len(c))] for c in directed_cycles(adj, cmax)]
    S['H'] = S['H'] + C; S['ncyc'] = len(C); S['gap'] = gap; S['xy'] = net0.get('xy'); S['flow'] = v
    return S

def det(nm, kmax=3.0, dk=0.01):
    S = build(nm); res = dict(S=S)
    for mode in ['HO', 'PW']:
        net = RealHFQ(S, mode=mode); t0 = time.time()
        kaps = np.round(np.arange(dk, kmax + 1e-9, dk), 4); x = np.zeros(net.N); X = []; jumps = []
        for kap in kaps:
            xn = settle(net, x, kap)
            if np.abs(xn - x).max() > 0.25 and len(X):          # a local breakdown inside (kap - dk, kap]
                jumps.append(kap)
            X.append(xn); x = xn
        X = np.array(X); res[mode] = dict(kaps=kaps, X=X)
        # refine every jump: bisection on max |dx| > 0.25
        J = []
        for kap in jumps:
            i = int(np.where(kaps == kap)[0][0]); lo, hi, xl = kaps[i-1], kap, X[i-1]
            while hi - lo > 2e-5:
                m = 0.5*(lo + hi); xm = settle(net, xl, m)
                if np.abs(xm - xl).max() > 0.25: hi = m
                else: lo, xl = m, xm
            xh = settle(net, xl, hi); dx = np.clip(xh - xl, 0, None)
            Jm = net.jac(xl, lo); w, V = np.linalg.eig(Jm); k = int(np.argmax(w.real))
            vr = np.abs(V[:, k].real); wl, U = np.linalg.eig(Jm.T); kl = int(np.argmax(wl.real)); ul = np.abs(U[:, kl].real)
            Er, Ec, _ = net.elasticities(xl, lo)
            # square-root approach of the spectral abscissa
            sc = []
            for dlt in [3e-3, 1e-3, 3e-4, 1e-4, 3e-5]:
                if lo - dlt <= kaps[i-1]: continue
                xd = settle(net, X[i-1], lo - dlt)
                sc.append((dlt, spectral_abscissa(net.jac(xd, lo - dlt))[0]))
            cos = float(vr @ dx/(np.linalg.norm(vr)*np.linalg.norm(dx) + 1e-15))
            J.append(dict(kc=lo, sabs=w[k].real, v=vr, u=ul, dx=dx, cos=cos, size=int((dx > 0.25).sum()),
                          margin=float(np.max((Ec - Er)*net.s(xl)*net.cap(xl)/np.maximum(xl, 1e-9))), sc=sc,
                          xl=xl, xh=xh))
        res[mode]['jumps'] = J
        print(nm, mode, 'jumps', len(J), 'time', round(time.time() - t0, 1),
              'cos median', np.round(np.median([j['cos'] for j in J]), 3) if J else None, flush=True)
    pickle.dump(res, open(f'out/real_det_{nm}.pkl', 'wb'))

def stoch(nm, Qs=(None, 20, 50, 100, 200, 400), seeds=4, nfirst=6, rate=1e-4):
    """slow demand ramps; cluster breakdown scale versus storage Q (noise level); Q=None: deterministic ramp"""
    D = pickle.load(open(f'out/real_det_{nm}.pkl', 'rb')); S = D['S']; net = RealHFQ(S, mode='HO')
    J = [j for j in D['HO']['jumps'] if (j['dx'] > 0.25).sum() > 0][:nfirst]
    cl = [np.where(j['dx'] > 0.25)[0] for j in J]
    mid = [0.5*(j['xl'][c].mean() + j['xh'][c].mean()) for j, c in zip(J, cl)]
    k0 = 0.8*J[0]['kc']; k1 = J[-1]['kc'] + 0.02; T = (k1 - k0)/rate; dt = 0.05
    out = {}; x0 = settle(net, np.zeros(net.N), k0)
    for Q in Qs:
        for sd in (range(seeds) if Q else [0]):
            rng = np.random.default_rng(1000*(Q or 0) + sd); t0 = time.time(); kb = [np.nan]*len(J)
            x = x0.copy(); q = np.round(x0*Q) if Q else None
            for n in range(int(T/dt)):
                kap = k0 + rate*n*dt
                if Q:
                    _, a, dep = net.rhs(q/Q, kap)
                    q = np.clip(q + rng.poisson(np.maximum(a, 0)*Q*dt) - np.minimum(rng.poisson(np.maximum(dep, 0)*Q*dt), q), 0, Q)
                else:
                    x = np.clip(x + dt*net.rhs(x, kap)[0], 0, 1)
                if n % 20 == 0:
                    xx = q/Q if Q else x
                    for c_i, (c, m) in enumerate(zip(cl, mid)):
                        if np.isnan(kb[c_i]) and xx[c].mean() > m: kb[c_i] = kap
            out[(Q, sd)] = kb
            print(nm, 'Q', Q, 'seed', sd, np.round(np.array([j['kc'] for j in J]) - np.array(kb), 4), round(time.time() - t0, 1), flush=True)
    pickle.dump(dict(kc=[j['kc'] for j in J], kb=out, rate=rate), open(f'out/real_stoch_{nm}.pkl', 'wb'))

if __name__ == '__main__':
    {'det': det, 'stoch': stoch}[sys.argv[1]](sys.argv[2])

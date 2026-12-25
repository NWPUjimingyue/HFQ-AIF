"""HFQ dynamics on a general (real) network: directed downstream adjacency and hyperedges of mixed order.
Deterministic continuation of the minimal (free-flow) equilibrium, Jacobian, spectral abscissa,
local elasticities (Theorem 2), and tau-leaping stochastic simulation."""
import numpy as np, scipy.sparse as sp
from scipy.integrate import solve_ivp

class Par:
    def __init__(self, th=0.05, p=4, h=4, ka=0.5, alpha=0.1, beta=0.8):
        self.th, self.p, self.h, self.ka, self.alpha, self.beta = th, p, h, ka, alpha, beta

class RealHFQ:
    def __init__(self, S, P=None, mode='HO'):
        self.P = P or Par(); self.mode = mode; self.N = N = S['N']; self.r = S['r'].astype(float)
        rows = [i for i in range(N) for j in S['down'][i]]; cols = [j for i in range(N) for j in S['down'][i]]
        self.A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(N, N))
        self.d = np.asarray(self.A.sum(1)).ravel()
        H = [e for e in S['H'] if len(e) >= 2]; self.H = H
        M = max(len(e) for e in H); E = len(H)
        self.Hm = -np.ones((E, M), int)
        for k, e in enumerate(H): self.Hm[k, :len(e)] = e
        self.size = np.array([len(e) for e in H]); self.mask = self.Hm >= 0
        self.k = np.bincount(self.Hm[self.mask], minlength=N).astype(float)
    # ---- model functions ----
    def phi(self, x):
        P = self.P; x = np.clip(x, 0, 1); return x**P.h/(x**P.h + P.ka**P.h)
    def dphi(self, x):
        P = self.P; x = np.clip(x, 1e-12, 1); u = x**P.h; K = P.ka**P.h; return P.h*u*K/(x*(u + K)**2)
    def s(self, x): return x/(x + self.P.th)
    def ds(self, x): return self.P.th/(x + self.P.th)**2
    def psi(self, x): return 1 - np.clip(x, 0, 1)**self.P.p
    def dpsi(self, x): return -self.P.p*np.clip(x, 0, 1)**(self.P.p - 1)
    # ---- blocking ----
    def gamma_members(self, f):
        """Gamma_{e minus i} for every (hyperedge, member slot); HO: product of others; PW: mean of others^m"""
        F = np.where(self.mask, f[np.maximum(self.Hm, 0)], 1.0)
        if self.mode == 'HO':
            M = F.shape[1]; pre = np.ones_like(F); suf = np.ones_like(F)
            for q in range(1, M): pre[:, q] = pre[:, q-1]*F[:, q-1]
            for q in range(M-2, -1, -1): suf[:, q] = suf[:, q+1]*F[:, q+1]
            return pre*suf
        m = (self.size - 1)[:, None]
        Fm = np.where(self.mask, F**m, 0.0); tot = Fm.sum(1, keepdims=True)
        return (tot - Fm)/m
    def cap(self, x):
        P = self.P; f = self.phi(x)
        Bp = np.where(self.d > 0, (self.A @ f)/np.maximum(self.d, 1), 0.0)
        G = self.gamma_members(f)
        Bh = np.bincount(self.Hm[self.mask], weights=G[self.mask], minlength=self.N)/np.maximum(self.k, 1)
        return 1 - P.alpha*Bp - P.beta*Bh
    def rhs(self, x, kap, gate=None):
        inflow = kap*self.r*self.psi(x)*(1.0 if gate is None else gate); out = self.s(x)*self.cap(x)
        return inflow - out, inflow, out
    def jac(self, x, kap):
        """dense Jacobian of the open-loop vector field"""
        P = self.P; N = self.N; f = self.phi(x); df = self.dphi(x); c = self.cap(x); sx = self.s(x)
        J = np.zeros((N, N))
        # pairwise spillback: dc_i/dx_j = -alpha A_ij phi'_j / d_i
        Ac = self.A.tocoo()
        np.add.at(J, (Ac.row, Ac.col), P.alpha*df[Ac.col]/np.maximum(self.d[Ac.row], 1))
        # higher-order: dGamma_{e\i}/dx_j
        for e in self.H:
            e = np.array(e); m = len(e) - 1
            for i in e:
                oth = e[e != i]
                for j in oth:
                    if self.mode == 'HO':
                        g = df[j]*np.prod(f[oth[oth != j]])
                    else:
                        g = df[j]*f[j]**(m-1)          # d/dx_j of (1/m) phi_j^m, times m
                    J[i, j] += P.beta*g/self.k[i]
        J = J*sx[:, None]                          # -s_i dc_i/dx_j >= 0
        J[np.diag_indices(N)] = kap*self.r*self.dpsi(x) - self.ds(x)*c
        return J
    def elasticities(self, x, kap):
        """local restoring and capacity-drop elasticities at an equilibrium (Theorem 2(iv))"""
        J = self.jac(x, kap); off = J.copy(); off[np.diag_indices(self.N)] = 0
        c = self.cap(x); sx = self.s(x)
        Er = x*self.ds(x)/sx - x*self.dpsi(x)/self.psi(x)
        Ec = (off @ x)/(sx*c)
        return Er, Ec, J

def settle(net, x0, kap, T=4000, tol=1e-10):
    """integrate from x0 to a stationary state (stiff solver), then polish by Newton steps"""
    fun = lambda t, x: net.rhs(np.clip(x, 0, 1), kap)[0]
    sol = solve_ivp(fun, (0, T), x0, method='LSODA', rtol=1e-8, atol=1e-10)
    x = np.clip(sol.y[:, -1], 0, 1)
    for _ in range(8):
        F = net.rhs(x, kap)[0]
        if np.abs(F).max() < tol: break
        J = net.jac(x, kap)
        try: dx = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError: break
        if np.abs(dx).max() > 0.05: break
        x = np.clip(x + dx, 0, 1)
    return x

def spectral_abscissa(J):
    w, V = np.linalg.eig(J); k = int(np.argmax(w.real)); return w[k].real, np.abs(V[:, k].real)

def continuation(net, kaps, jump=0.03):
    """minimal-equilibrium branch: x_min(kappa) is reached from x_min of the previous kappa (monotonicity)"""
    x = np.zeros(net.N); out = []
    for kap in kaps:
        x = settle(net, x, kap); out.append(x.copy())
    return np.array(out)

def critical_scale(net, k_lo, k_hi, x_lo, tol=2e-4, jump=0.02):
    """bisection for the breakdown scale kappa_c of the minimal branch, starting from x_min(k_lo)"""
    m0 = x_lo.mean()
    while k_hi - k_lo > tol:
        km = 0.5*(k_lo + k_hi); xm = settle(net, x_lo, km)
        if xm.mean() - m0 > jump: k_hi = km
        else: k_lo, x_lo = km, xm
    return k_lo, x_lo

def simulate(net, kap_of_t, T, Q=20, dt=0.05, rng=None, x0=None, rec=1.0, thr=0.7):
    """tau-leaping in vehicle units (uniform storage Q, time unit = clearance time)"""
    rng = rng or np.random.default_rng(); q = np.zeros(net.N) if x0 is None else np.round(x0*Q)
    out = []; K = int(round(rec/dt)); first = np.full(net.N, np.nan)
    for n in range(int(round(T/dt)) + 1):
        t = n*dt; x = q/Q; _, a, dep = net.rhs(x, kap_of_t(t))
        na = rng.poisson(np.maximum(a, 0)*Q*dt); nd = rng.poisson(np.maximum(dep, 0)*Q*dt)
        q = np.clip(q + na - np.minimum(nd, q), 0, Q)
        jam = q/Q > thr; first[jam & np.isnan(first)] = t
        if n % K == 0: out.append((t, kap_of_t(t), x.mean(), jam.mean(), dep.sum()))
    return np.array(out), first

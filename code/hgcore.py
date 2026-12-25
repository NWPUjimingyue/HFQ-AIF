"""Core: hypergraph fluid-queue model (HFQ) -- generators, overlap metric, ODE/stochastic integrators."""
import numpy as np, scipy.sparse as sp
from math import ceil, sqrt

# ---------------- model functions ----------------
class Params:
    def __init__(self, th=0.05, p=4, h=4, ka=0.5, alpha=0.0, beta=0.8, Q=20, mu=0.5):
        self.th, self.p, self.h, self.ka, self.alpha, self.beta, self.Q, self.mu = th, p, h, ka, alpha, beta, Q, mu
def phi(x, P):  x=np.clip(x,0,1); return x**P.h/(x**P.h + P.ka**P.h)
def s(x, P):    return x/(x+P.th)
def psi(x, P):  return 1 - np.clip(x,0,1)**P.p

# ---------------- hypergraph generation ----------------
def clique_hypergraph(N, g=5):
    """Disjoint complete 3-uniform hypergraphs on g nodes -> maximal overlap T=1 (k=C(g-1,2))."""
    assert N % g == 0
    tri = []
    for b in range(N//g):
        nodes = range(b*g, (b+1)*g)
        nodes = list(nodes)
        for a in range(g):
            for c in range(a+1, g):
                for d in range(c+1, g):
                    tri.append((nodes[a], nodes[c], nodes[d]))
    return np.array(tri, dtype=np.int64)

def rewire(tri, nswap, rng):
    """Degree-preserving rewiring: pick two triads, swap one member each (no duplicate nodes/edges)."""
    tri = tri.copy(); E = len(tri)
    existing = set(tuple(sorted(t)) for t in tri)
    done = 0; tries = 0
    while done < nswap and tries < 50*nswap:
        tries += 1
        a, b = rng.integers(E, size=2)
        if a == b: continue
        ia, ib = rng.integers(3, size=2)
        u, v = tri[a, ia], tri[b, ib]
        if u == v or v in tri[a] or u in tri[b]: continue
        na = tri[a].copy(); na[ia] = v; nb = tri[b].copy(); nb[ib] = u
        ka, kb = tuple(sorted(na)), tuple(sorted(nb))
        if ka in existing or kb in existing or ka == kb: continue
        existing.discard(tuple(sorted(tri[a]))); existing.discard(tuple(sorted(tri[b])))
        existing.add(ka); existing.add(kb)
        tri[a] = na; tri[b] = nb; done += 1
    return tri

def overlap_T(tri, N):
    """Intra-order hyperedge overlap T^(2) (Malizia et al. 2025, Nat Commun)."""
    nb = [set() for _ in range(N)]; k = np.zeros(N, int)
    for t in tri:
        for i in t:
            k[i] += 1
            for j in t:
                if j != i: nb[i].add(j)
    S = np.array([len(z) for z in nb]); Ti = np.zeros(N)
    for i in range(N):
        if k[i] <= 1: continue
        Sp = 2*k[i]; Sm = ceil((1+sqrt(1+8*k[i]))/2)
        Ti[i] = 1 - (S[i]-Sm)/(Sp-Sm)
    return float((k*Ti).sum()/k.sum()), Ti, S, k

def random_regular_pairs(N, d, rng):
    import networkx as nx
    G = nx.random_regular_graph(d, N, seed=int(rng.integers(1<<30)))
    return np.array(list(G.edges()), dtype=np.int64)

# ---------------- network operators ----------------
class Net:
    def __init__(self, N, tri, pairs, P):
        self.N, self.tri, self.pairs, self.P = N, tri, pairs, P
        E = len(tri)
        # incidence (node i, triad e, position)
        rows = tri.ravel(); cols = np.repeat(np.arange(E), 3)
        self.Inc = sp.csr_matrix((np.ones(3*E), (rows, cols)), shape=(N, E))
        self.k = np.asarray(self.Inc.sum(1)).ravel()
        if pairs is not None and len(pairs):
            A = sp.coo_matrix((np.ones(2*len(pairs)), (np.r_[pairs[:,0],pairs[:,1]], np.r_[pairs[:,1],pairs[:,0]])), shape=(N,N)).tocsr()
            self.A = A; self.d = np.asarray(A.sum(1)).ravel()
        else:
            self.A = None; self.d = np.ones(N)
    def blocking(self, x, mode='HO', r=1.0):
        """Average higher-order blocking pressure per node (triads, m=2).
        HO : irreducible product of the other members' spillback probabilities (AND).
        PW : pairwise surrogate with identical homogeneous mean field: mean of phi_j^2 over partners (OR-like).
        R  : power-mean family M_r(phi_j^2, phi_k^2); r->0 gives HO, r=1 gives PW."""
        P = self.P; f = phi(x, P); t = self.tri
        ft = f[t]
        a, b = [ft[:,1],ft[:,0],ft[:,0]], [ft[:,2],ft[:,2],ft[:,1]]
        if mode == 'HO':
            oth = np.stack([a[q]*b[q] for q in range(3)], 1)
        elif mode == 'PW':
            oth = np.stack([(a[q]**2+b[q]**2)/2 for q in range(3)], 1)
        elif mode == 'R':
            if abs(r) < 1e-9: oth = np.stack([a[q]*b[q] for q in range(3)], 1)
            else: oth = np.stack([(((a[q]**2)**r+(b[q]**2)**r)/2)**(1/r) for q in range(3)], 1)
        elif mode == 'CL':   # clique-projection (average of phi, not iso-mean-field)
            oth = np.stack([(a[q]+b[q])/2 for q in range(3)], 1)
        else: raise ValueError(mode)
        B = np.bincount(t.ravel(), weights=oth.ravel(), minlength=self.N)/np.maximum(self.k,1)
        Bp = (self.A @ f)/self.d if self.A is not None else 0.0
        return B, Bp
    def rhs(self, x, rho, mode='HO', gate=None, r=1.0):
        P = self.P; B, Bp = self.blocking(x, mode, r)
        c = 1 - P.alpha*Bp - P.beta*B
        inflow = rho*psi(x, P) if gate is None else rho*psi(x,P)*gate
        return inflow - c*s(x, P), inflow, c*s(x,P)

def simulate_stoch(net, rho_of_t, x0, T, dt=0.05, mode='HO', rng=None, record_every=1.0, clamp=None):
    """Tau-leaping in vehicle units. Time unit = Q/mu (link clearance time). rho may be scalar or per-node array."""
    P = net.P; Q = P.Q; rng = rng or np.random.default_rng()
    q = np.round(np.clip(x0,0,1)*Q).astype(float)
    nrec = int(T/record_every)+1; out_x = []; out_thr = []; out_t = []
    steps = int(round(T/dt)); rec_k = int(round(record_every/dt))
    for n in range(steps+1):
        t = n*dt; x = q/Q
        rho = rho_of_t(t)
        _, a, dep = net.rhs(x, rho, mode)
        # rates in vehicles per time unit: (Q) * rate_in_x_units
        na = rng.poisson(np.maximum(a,0)*Q*dt); nd = rng.poisson(np.maximum(dep,0)*Q*dt)
        q = np.clip(q + na - np.minimum(nd, q), 0, Q)
        if clamp is not None:
            idx, val, until = clamp
            if t < until: q[idx] = val*Q
        if n % rec_k == 0:
            out_t.append(t); out_x.append(q/Q); out_thr.append(dep)
    return np.array(out_t), np.array(out_x), np.array(out_thr)

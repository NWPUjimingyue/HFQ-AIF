import numpy as np
from scipy.special import ndtr
from gridsim import N_, E_, S_, W_
GREEN = {0: (N_, S_), 1: (E_, W_), 2: ()}
DT = 10   # decision epoch (s)

class Beliefs:
    """Shared link-level belief. kind='grid': exact discrete Bayes filter over vehicle counts n=0..Q
    (handles the non-monotone, occlusion-affected observation model without linearisation);
    kind='ekf': extended Kalman filter (original). Both expose mean mu and variance v."""
    def __init__(self, g, noise, kind='grid'):
        self.g, self.noise, self.kind = g, noise, kind; L = g.L; Q = g.Q
        self.mu = np.zeros(L); self.v = np.full(L, 4.0); self.lam_ext = np.zeros(L); self.flow_in = np.zeros(L); self.prev = np.zeros(L)
        self.ns = np.arange(Q+1, dtype=float)
        self.P = np.zeros((L, Q+1)); self.P[:, 0] = 1.0
    def pdet(self, n):
        x = np.clip(n/self.g.Q, 0, 1.2); return np.clip(0.95 - 0.35*self.noise*x**2, 0.05, 1.0)
    def update(self, o):
        g = self.g; Q = g.Q
        if self.kind == 'ekf':
            qproc = 1.0 + 0.6*np.abs(self.flow_in)*DT + 0.5
            mpri = np.clip(self.mu, 0, Q); vpri = self.v + qproc
            p = self.pdet(mpri); dp = (self.pdet(mpri+0.5)-self.pdet(mpri-0.5))
            H = p + mpri*dp; Rn = mpri*p*(1-p) + self.noise**2 + 1e-3
            K = vpri*H/(H*H*vpri + Rn)
            self.mu = np.clip(mpri + K*(o - p*mpri), 0, Q); self.v = np.maximum((1-K*H)*vpri, 1e-2)
        else:
            # predict: Gaussian random-walk kernel with flow-dependent variance (reflecting bounds)
            qproc = 1.0 + 0.6*np.abs(self.flow_in)*DT + 0.5
            ns = self.ns; d = ns[None, :, None] - ns[None, None, :]          # 1 x Q+1 x Q+1
            K = np.exp(-0.5*d**2/qproc[:, None, None]); K /= K.sum(1, keepdims=True)
            prior = np.einsum('lj,lij->li', self.P, K)
            p = self.pdet(ns); m = ns*p; var = ns*p*(1-p) + self.noise**2 + 0.25
            lik = np.exp(-0.5*(o[:, None]-m[None, :])**2/var[None, :])/np.sqrt(var[None, :])
            post = prior*lik + 1e-300; post /= post.sum(1, keepdims=True)
            self.P = post; self.mu = post@ns; self.v = np.maximum(post@(ns**2) - self.mu**2, 1e-2)
        inc = (self.mu - self.prev)/DT; self.flow_in = 0.8*self.flow_in + 0.2*np.clip(inc + 0.5*g.served/DT, 0, 1)
        self.prev = self.mu.copy(); g.served[:] = 0
        self.lam_ext = 0.7*self.lam_ext + 0.3*g.ext_arr/DT; g.ext_arr[:] = 0

class Base:
    name = 'base'
    def __init__(self, g, B):
        self.g, self.B = g, B; self.red = np.zeros((len(g.I), 4)); self.last = np.zeros(len(g.I), int)
        self.closed = np.zeros(len(g.I), int)
        self.ent_of = [[int(g.in_link[k, a]) for a in range(4) if g.is_entry[g.in_link[k, a]]] for k in range(len(g.I))]
    def feasible(self, k, allow_hold=False):
        """hard feasible-policy set: conflict-free phases (capacity-polytope vertices); max red 60 s"""
        acts = [0, 1]
        starving = [a for a in range(4) if self.red[k, a] >= 60 and self.g.in_link[k, a] >= 0]
        if starving:
            need = [ph for ph in (0, 1) if any(a in GREEN[ph] for a in starving)]
            acts = [a for a in acts if a in need] or acts
        return acts
    def gate_feasible(self, k):
        """boundary metering: an entry gate may stay closed for at most two consecutive epochs (20 s)"""
        if not self.ent_of[k]: return [1]
        return [1] if self.closed[k] >= 3 else [1, 0]
    def apply(self, k, a, gate=1):
        self.g.set_phase(k, a); self.last[k] = a
        for l in self.ent_of[k]: self.g.gate[l] = bool(gate)
        self.closed[k] = 0 if gate else self.closed[k] + 1
        for s_ in range(4): self.red[k, s_] = 0 if s_ in GREEN[a] else self.red[k, s_] + DT
    def decide(self, t): pass

class FixedTime(Base):
    name = 'FT'
    def __init__(self, g, B, green=30):
        super().__init__(g, B); self.green = green
    def decide(self, t):
        for k in range(len(self.g.I)): self.apply(k, (t//self.green) % 2)

class MaxPressure(Base):
    name = 'MP'
    def __init__(self, g, B, min_green=10):
        super().__init__(g, B); self.min_green = min_green; self.since = np.zeros(len(g.I))
    def decide(self, t):
        g, mu = self.g, self.B.mu; tr = g.turn
        for k in range(len(g.I)):
            self.since[k] += DT
            if self.since[k] < self.min_green: self.apply(k, self.last[k]); continue
            best, ba = -1e9, 0
            for ph in self.feasible(k, allow_hold=False):
                pr = 0.0
                for a in GREEN[ph]:
                    l = g.in_link[k, a]; hd = (a+2) % 4
                    for d, r in (((hd+3) % 4, tr[0]), (hd, tr[1]), ((hd+1) % 4, tr[2])):
                        lo = g.out_link[k, d]; pr += r*(mu[l] - (mu[lo] if lo >= 0 else 0.0))
                if pr > best + 1e-9: best, ba = pr, ph
            if ba != self.last[k]: self.since[k] = 0
            self.apply(k, ba)

class Planner(Base):
    """Shared fluid prediction model over the intersection's local links (vectorised over policies).
    Actions: act in {0,1,2,3}; phase = act % 2 (0: NS, 1: EW); entry gate open iff act < 2.
    AIF: Gaussian beliefs (mean+variance), risk + ambiguity, softmax policy posterior with precision gamma.
    MPC: certainty-equivalent version of the same model (zero variance, no ambiguity, argmin)."""
    def __init__(self, g, B, H=2, kappa=0.8, w=None, uncertainty=True, ambiguity=True, ho=True,
                 gamma=8.0, hard=True, stochastic=True, gating=True, xcr=0.33, min_green=0, floor=0.02):
        self.floor = floor   # model-error s.d. of the predicted regional occupancy
        super().__init__(g, B); self.min_green = min_green; self.since = np.full(len(g.I), 1e9); self.H, self.kappa = H, kappa; self.unc, self.amb, self.ho = uncertainty, ambiguity, ho
        self.gamma, self.hard, self.stoch, self.gating = gamma, hard, stochastic, gating
        self.w = dict(q=1.0, spill=2.0, box=4.0, cyc=4.0, serve=1.0, gate=0.8, amb=0.15, red=0.002, acc=6.0)
        self.xcr = xcr
        if w: self.w.update(w)
        K = len(g.I); tr = g.turn
        self.Rk = np.zeros((K, 4, 4))
        for k in range(K):
            for a in range(4):
                hd = (a+2) % 4
                for d, r in (((hd+3) % 4, tr[0]), (hd, tr[1]), ((hd+1) % 4, tr[2])): self.Rk[k, a, d] = r
        self.cyc_of = {}
        for ci, cyc in enumerate(g.cycles):
            for l in cyc: self.cyc_of.setdefault(int(l), []).append(ci)
        import itertools
        self.pol_int = np.array(list(itertools.product((0, 1), repeat=H)))
        self.pol_edge = np.array(list(itertools.product((0, 1, 2, 3), repeat=H))) if gating else self.pol_int
        self.GM = np.array([[1 if s_ in GREEN[a % 2] else 0 for s_ in range(4)] for a in range(4)], float)
        self.is_ent_side = np.array([[bool(g.is_entry[g.in_link[k, a]]) for a in range(4)] for k in range(K)])
    def pex(self, m, v, thr):
        if self.unc: return 1.0 - ndtr((thr - m)/np.sqrt(v + 1e-9))
        return (m >= thr).astype(float)
    def policies(self, k):
        pols = self.pol_edge if self.ent_of[k] else self.pol_int
        # feasibility: phases (max-red rule) and gate (<= 2 consecutive closed epochs)
        okp = self.feasible(k) if self.hard else [0, 1]
        if self.hard and self.since[k] + DT < self.min_green and self.last[k] in okp: okp = [self.last[k]]   # minimum green
        keep = np.isin(pols[:, 0] % 2, okp)
        if self.ent_of[k] and self.gating:
            run = np.full(len(pols), self.closed[k]); ok = np.ones(len(pols), bool)
            for s_ in range(pols.shape[1]):
                cl = pols[:, s_] >= 2; run = np.where(cl, run+1, 0)
                if self.hard: ok &= run <= 3
            keep &= ok
        return pols[keep]
    def G_batch(self, k, pols):
        g, B, Q, w = self.g, self.B, self.g.Q, self.w
        ins = g.in_link[k]; outs = g.out_link[k]; valid = outs >= 0; Rk = self.Rk[k]; ent = self.is_ent_side[k]
        P = len(pols)
        mi = np.tile(B.mu[ins], (P, 1)); vi = np.tile(B.v[ins], (P, 1))
        mo = np.tile(np.where(valid, B.mu[np.maximum(outs, 0)], 0.0), (P, 1))
        vo = np.tile(np.where(valid, B.v[np.maximum(outs, 0)], 1e-6), (P, 1))
        lam_in = np.where(ent, 0.0, B.flow_in[ins])
        lam_open = np.where(ent, np.minimum(g.sat, B.lam_ext[ins] + g.buf[ins]/DT), 0.0)
        rem = []
        if self.ho:
            for d in range(4):
                l = outs[d]; fac = []
                if l >= 0:
                    for ci in self.cyc_of.get(int(l), []):
                        others = [j for j in g.cycles[ci] if j != l]
                        fac.append(np.prod(self.pex(B.mu[others], B.v[others], self.kappa*Q)))
                rem.append(np.array(fac))
        cur = np.full(P, self.last[k]); red = np.tile(self.red[k], (P, 1)); Gt = np.zeros(P)
        # regional accumulation belief (mean occupancy of internal links): Gaussian from link beliefs
        Lint = g.internal; capN = len(Lint)*Q
        xa = B.mu[Lint].sum()/capN; va = B.v[Lint].sum()/capN**2 + self.floor**2
        n_ent = max(1, sum(len(e) for e in self.ent_of))
        for step in range(pols.shape[1]):
            act = pols[:, step]; A = act % 2; gate = (act < 2).astype(float); GMa = self.GM[A]
            if self.ent_of[k] and self.gating:
                # own gate decision shifts regional inflow; other gates assumed open (local best response)
                xa_p = xa + (gate*lam_open.sum()*DT - lam_open.sum()*DT)/capN*n_ent/4.0
                pacc = self.pex(np.atleast_1d(xa_p), va, self.xcr)
                accrisk = self.w['acc']*(-np.log1p(-np.clip(pacc, 0, 0.999)))
            gtime = DT - g.lost*(A != cur)
            pfull = np.where(valid, self.pex(mo, vo, Q-1.5), 0.0)
            pb = pfull @ Rk.T
            cap = g.sat*gtime[:, None]*(1-pb)
            serve = np.minimum(np.maximum(mi, 0), cap)*GMa
            pbox = 1 - np.prod(1 - g.p_box*pb*GMa, axis=1)
            inflow_o = (serve @ Rk)*valid
            mo = mo + inflow_o; vo = vo + 0.5*inflow_o
            arr = (lam_in[None, :] + gate[:, None]*lam_open[None, :])*DT
            mi = np.clip(mi + arr - serve, 0, Q); vi = vi + 0.6*arr + serve*0.3 + 0.5
            mo = np.clip(mo - 0.25*DT*(mo > 0.5)*valid, 0, Q)
            risk = w['q']*((mi**2).sum(1) + (mo**2).sum(1) + self.unc*(vi.sum(1) + (vo*valid).sum(1)))/(Q*Q)
            pspill = np.where(valid, self.pex(mo, vo, self.kappa*Q), 0.0)
            pspill_in = self.pex(mi, vi, self.kappa*Q)*ent
            risk += w['spill']*(-np.log1p(-np.clip(pspill, 0, 0.999))).sum(1)
            risk += w['spill']*(-np.log1p(-np.clip(pspill_in, 0, 0.999))).sum(1)
            risk += w['box']*(-np.log1p(-np.clip(pbox, 0, 0.999)))
            if self.ho:
                for d in range(4):
                    if len(rem[d]) == 0: continue
                    pc = np.clip(pspill[:, d:d+1]*rem[d][None, :], 0, 0.999)
                    risk += w['cyc']*(-np.log1p(-pc)).sum(1)
            risk -= w['serve']*serve.sum(1)/(g.sat*DT)
            risk += w['gate']*(1-gate)*lam_open.sum()*DT/(g.sat*DT)
            if self.ent_of[k] and self.gating: risk += accrisk
            red = np.where(GMa > 0, 0, red + DT)
            risk += w['red']*(red**2).sum(1)/100.0
            if not self.hard:
                risk += 5.0*((red >= 60) & (ins >= 0)[None, :]).sum(1)
            amb = 0.0
            if self.amb:
                pm = B.pdet(mi); po = B.pdet(mo)
                amb = 0.5*np.log(2*np.pi*np.e*(mi*pm*(1-pm) + B.noise**2 + 1e-3)).sum(1) + \
                      (0.5*np.log(2*np.pi*np.e*(mo*po*(1-po) + B.noise**2 + 1e-3))*valid).sum(1)
                amb = w['amb']*amb
            Gt += (0.9**step)*(risk + amb); cur = A
        if not self.hard and self.since[k] + DT < self.min_green:   # penalty-only treatment of the minimum green
            Gt += 5.0*((pols[:, 0] % 2) != self.last[k])
        if not self.hard and self.ent_of[k] and self.gating:   # penalty-only treatment of the gate rule
            run = np.full(P, self.closed[k])
            for s_ in range(pols.shape[1]):
                cl = pols[:, s_] >= 2; run = np.where(cl, run+1, 0); Gt += 5.0*(run > 3)
        return Gt
    def decide(self, t):
        g = self.g
        for k in range(len(g.I)):
            pols = self.policies(k)
            Gs = self.G_batch(k, pols)
            if self.stoch:
                pr = np.exp(-self.gamma*(Gs - Gs.min())); pr /= pr.sum()
                firsts = np.unique(pols[:, 0]); probs = np.array([pr[pols[:, 0] == a].sum() for a in firsts])
                a = int(firsts[g.rng.choice(len(firsts), p=probs/probs.sum())])
            else:
                a = int(pols[int(np.argmin(Gs)), 0])
            self.since[k] = 0 if (a % 2) != self.last[k] else self.since[k] + DT
            self.apply(k, a % 2, gate=int(a < 2))

class AIF(Planner):
    name = 'AIF'
class MPC(Planner):
    name = 'MPC'
    def __init__(self, g, B, **kw):
        kw.setdefault('uncertainty', False); kw.setdefault('ambiguity', False); kw.setdefault('stochastic', False)
        super().__init__(g, B, **kw)

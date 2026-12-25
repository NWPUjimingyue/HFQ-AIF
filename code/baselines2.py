"""Additional metering baselines and ablations.
MPCabs : certainty-equivalent MPC whose gate uses an ABSOLUTE threshold (close iff the predicted mean occupancy under admission reaches xcr).
CCMPC  : chance-constrained MPC with the beliefs of AIF (close iff P(occupancy > xcr) > delta), deterministic, no ambiguity.
PIMP   : max pressure plus proportional-integral perimeter gating of the regional mean occupancy (feedback gating)."""
import numpy as np
from controllers import Planner, MaxPressure, AIF, DT
from scipy.special import ndtr

class _AbsGate(Planner):
    delta = None
    def G_batch(self, k, pols):
        acc = self.w['acc']; self.w['acc'] = 0.0
        G = super().G_batch(k, pols); self.w['acc'] = acc
        if not (self.ent_of[k] and self.gating): return G
        g, B = self.g, self.B; Lint = g.internal; capN = len(Lint)*g.Q
        xa = B.mu[Lint].sum()/capN; va = B.v[Lint].sum()/capN**2 + self.floor**2
        viol = (xa >= self.xcr) if self.delta is None else (1 - ndtr((self.xcr - xa)/np.sqrt(va + 1e-9)) > self.delta)
        if viol:
            for s_ in range(pols.shape[1]): G = G + 0.9**s_*acc*6.9*(pols[:, s_] < 2)
        return G
class MPCabs(_AbsGate):
    def __init__(self, g, B, **kw):
        super().__init__(g, B, floor=0.0, uncertainty=False, ambiguity=False, stochastic=False, **kw)
class CCMPC(_AbsGate):
    delta = 0.077
    def __init__(self, g, B, floor=0.02, **kw):
        super().__init__(g, B, floor=floor, uncertainty=True, ambiguity=False, stochastic=False, **kw)
class PIMP(MaxPressure):
    def __init__(self, g, B, xset=0.21, Kp=10.0, Ki=1.0, min_green=30):
        super().__init__(g, B, min_green=min_green); self.xset, self.Kp, self.Ki = xset, Kp, Ki
        self.r = 1.0; self.xp = 0.0; self.cr = {int(l): i/len(g.entries) for i, l in enumerate(g.entries)}
    def decide(self, t):
        g = self.g; x = self.B.mu[g.internal].mean()/g.Q
        self.r = float(np.clip(self.r - self.Kp*(x - self.xp) + self.Ki*(self.xset - x), 0.25, 1.0)); self.xp = x
        super().decide(t)
        for l in self.cr:
            self.cr[l] += self.r; op = self.cr[l] >= 1 - 1e-9
            if op: self.cr[l] -= 1
            g.gate[l] = op
CLS = {'MPCabs': MPCabs, 'CCMPC': CCMPC, 'PIMP': PIMP}

"""Signalized grid driven by recorded real demand (Hangzhou 4x4, Jinan 3x4 datasets of the traffic-signal-control
benchmark): the grid takes the topology of the real network, and vehicles enter at their recorded entry approach and
follow their recorded turn sequence. Demand is resampled from the recorded hour and scaled by kappa(t)."""
import numpy as np, json, os
from gridsim import Grid, N_, E_, S_, W_
DATA = os.environ.get('TSC_DATA', 'data/Advanced_XLight/data')
SETS = {'Hangzhou': ('Hangzhou/4_4/roadnet_4_4.json', 'Hangzhou/4_4/anon_4_4_hangzhou_real.json'),
        'Jinan': ('Jinan/3_4/roadnet_3_4.json', 'Jinan/3_4/anon_3_4_jinan_real.json'),
        'Jinan2500': ('Jinan/3_4/roadnet_3_4.json', 'Jinan/3_4/anon_3_4_jinan_real_2500.json'),
        'Jinan2000': ('Jinan/3_4/roadnet_3_4.json', 'Jinan/3_4/anon_3_4_jinan_real_2000.json')}
CF2GS = {0: E_, 1: N_, 2: W_, 3: S_}

def load_trips(dataset):
    """returns R, C, and trips as (start time, entry intersection, entry side, list of exit sides)"""
    rn, fl = SETS[dataset]; Rn = json.load(open(os.path.join(DATA, rn))); flow = json.load(open(os.path.join(DATA, fl)))
    real = [i['id'] for i in Rn['intersections'] if not i['virtual']]
    xs = sorted({int(i.split('_')[1]) for i in real}); ys = sorted({int(i.split('_')[2]) for i in real})
    C, R = len(xs), len(ys)
    def k_of(x, y): return (ys[-1] - y)*C + (x - xs[0])
    isreal = lambda x, y: xs[0] <= x <= xs[-1] and ys[0] <= y <= ys[-1]
    trips = []
    for f in flow:
        rd = [tuple(int(a) for a in r.split('_')[1:]) for r in f['route']]
        x, y, d = rd[0]; dx, dy = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1)}[d]
        if isreal(x, y) or not isreal(x + dx, y + dy): continue          # must start on an entry road
        k0 = k_of(x + dx, y + dy); side = (CF2GS[d] + 2) % 4
        exits = [CF2GS[r[2]] for r in rd[1:]]
        trips.append((f['startTime'], k0, side, exits))
    return R, C, trips

class RealGrid(Grid):
    def __init__(self, dataset='Hangzhou', win=150, **kw):
        R, C, trips = load_trips(dataset)
        super().__init__(R=R, C=C, **kw)
        self.trips = trips; self.win = win
        self.st = np.array([t[0] for t in trips], float)
        self.base = np.array([((self.st >= t - win) & (self.st < t + win)).sum()/(2*win) for t in range(3600)])
        tr = np.zeros(3)
        for _, k, a, ex in trips:
            hd = (a + 2) % 4
            for e in ex[:-1]:
                tr[{(hd + 3) % 4: 0, hd: 1, (hd + 1) % 4: 2}[e]] += 1; hd = e
        self.turn = tr/tr.sum()
        self.entry_of = {(int(self.down_int[l]), int(self.down_side[l])): l for l in self.entries}
    def reset(self, seed=None):
        super().reset(seed); self.bufr = {int(l): [] for l in self.entries}
    def _push_route(self, link, route):
        if route: e = route[0]; rest = route[1:]
        else: e = self._sample_turn(link); rest = None
        self.q[link].append([self.t + self.tff, e, -1, rest]); self.n[link] += 1; self.arrived[link] += 1
    def _push(self, link, rest=None):          # used only by box clearing in the base step (no route left)
        self._push_route(link, None)
    def step(self, kap, blocked_links=()):
        rng = self.rng; Q = self.Q; tm = self.t % 3600
        n = rng.poisson(kap*self.base[tm])
        if n:
            cand = np.where(np.abs(self.st - tm) <= self.win)[0]
            for i in rng.choice(cand, n):
                _, k, a, ex = self.trips[i]; l = self.entry_of[(k, a)]
                self.cum_demand += 1; self.ext_arr[l] += 1
                if self.buf[l] < self.buf_max: self.buf[l] += 1; self.bufr[l].append(ex)
                else: self.rejected += 1
        for l in self.entries:
            if self.buf[l] > 0 and self.n[l] < Q and self.gate[l] and rng.random() < self.sat:
                self.buf[l] -= 1; self._push_route(l, self.bufr[l].pop(0)); self.cum_enter += 1
        order = rng.permutation(len(self.I))
        for k in order:
            bx = self.box[k]
            if bx is not None:
                tl, since, rest = bx
                if self.n[tl] < Q and tl not in blocked_links:
                    self._push_route(tl, rest); self.box[k] = None
                elif self.t - since > self.box_wait:
                    alt = [self.out_link[k, d] for d in range(4) if self.out_link[k, d] == -2 or
                           (self.out_link[k, d] >= 0 and self.n[self.out_link[k, d]] < Q)]
                    if alt:
                        tl2 = alt[int(rng.integers(len(alt)))]
                        if tl2 == -2: self.cum_exit += 1
                        else: self._push_route(tl2, None)
                        self.box[k] = None
                continue
            if self.lost_left[k] > 0:
                self.lost_left[k] -= 1; continue
            ph = self.phase[k]
            if ph == 2: continue
            sides = (N_, S_) if ph == 0 else (E_, W_)
            for a in sides:
                l = self.in_link[k, a]; qq = self.q[l]
                if not qq or qq[0][0] > self.t: continue
                if rng.random() >= self.sat: continue
                head = qq[0]; d = head[1]; tl = self.out_link[k, d]
                if tl == -2:
                    qq.popleft(); self.n[l] -= 1; self.cum_exit += 1; self.served[l] += 1; continue
                if self.n[tl] < Q and tl not in blocked_links:
                    qq.popleft(); self.n[l] -= 1; self.served[l] += 1; self._push_route(tl, head[3])
                else:
                    self.block_cnt[l] += 1
                    if head[2] < 0: head[2] = self.t
                    if self.t - head[2] > self.reroute_wait:
                        head[1] = rng.choice([x for x in range(4) if x != a]); head[2] = self.t; head[3] = None
                    elif rng.random() < self.p_box and tl not in blocked_links:
                        qq.popleft(); self.n[l] -= 1; self.served[l] += 1; self.box[k] = (tl, self.t, head[3])
                        break
        self.veh_sec += self.n.sum() + self.buf.sum() + sum(b is not None for b in self.box)
        self.t += 1

"""Mesoscopic signalized grid simulator with spillback, head-of-line blocking, box blocking and gridlock.
Links are FIFO point queues with finite storage; vehicles carry their next turn. Time step 1 s."""
import numpy as np
from collections import deque
N_, E_, S_, W_ = 0, 1, 2, 3
DR = {N_: (-1, 0), E_: (0, 1), S_: (1, 0), W_: (0, -1)}

class Grid:
    def __init__(self, R=4, C=4, Q=20, sat=0.5, tff=10, turn=(0.15, 0.70, 0.15), p_box=0.10,
                 lost=4, reroute_wait=45, box_wait=20, buf_max=10, seed=0):
        self.R, self.C, self.Q, self.sat, self.tff, self.p_box, self.lost = R, C, Q, sat, tff, p_box, lost
        self.turn = np.array(turn)            # left, through, right
        self.reroute_wait = reroute_wait; self.box_wait = box_wait; self.buf_max = buf_max
        self.rng = np.random.default_rng(seed)
        self.I = [(r, c) for r in range(R) for c in range(C)]
        self.iid = {rc: k for k, rc in enumerate(self.I)}
        # links: (kind, from, to). in_link[i][a] = link arriving at intersection i from side a
        self.links = []; self.in_link = np.full((len(self.I), 4), -1); self.out_link = np.full((len(self.I), 4), -1)
        self.is_entry = []; self.down_int = []; self.down_side = []
        for k, (r, c) in enumerate(self.I):
            for d in range(4):
                dr, dc = DR[d]; rr, cc = r+dr, c+dc
                if 0 <= rr < R and 0 <= cc < C:
                    j = self.iid[(rr, cc)]; a = (d+2) % 4
                    lid = len(self.links); self.links.append(('int', k, j))
                    self.out_link[k, d] = lid; self.in_link[j, a] = lid
                    self.is_entry.append(False); self.down_int.append(j); self.down_side.append(a)
                else:
                    self.out_link[k, d] = -2          # sink
        for k, (r, c) in enumerate(self.I):
            for a in range(4):
                if self.in_link[k, a] == -1:
                    lid = len(self.links); self.links.append(('entry', -1, k))
                    self.in_link[k, a] = lid; self.is_entry.append(True); self.down_int.append(k); self.down_side.append(a)
        self.L = len(self.links); self.is_entry = np.array(self.is_entry)
        self.down_int = np.array(self.down_int); self.down_side = np.array(self.down_side)
        self.entries = np.where(self.is_entry)[0]; self.internal = np.where(~self.is_entry)[0]
        # upstream map: for internal link, which intersection/side feeds it
        self.up_int = np.full(self.L, -1); self.up_side = np.full(self.L, -1)
        for k in range(len(self.I)):
            for d in range(4):
                l = self.out_link[k, d]
                if l >= 0: self.up_int[l] = k; self.up_side[l] = d
        # hyperedges: block cycles (clockwise and counter-clockwise) and intersection conflict sets
        self.cycles = []
        for r in range(R-1):
            for c in range(C-1):
                a, b, cc_, d = self.iid[(r, c)], self.iid[(r, c+1)], self.iid[(r+1, c+1)], self.iid[(r+1, c)]
                cw = [self.out_link[a, E_], self.out_link[b, S_], self.out_link[cc_, W_], self.out_link[d, N_]]
                ccw = [self.out_link[a, S_], self.out_link[d, E_], self.out_link[cc_, N_], self.out_link[b, W_]]
                self.cycles += [cw, ccw]
        self.cycles = np.array(self.cycles)
        self.boxsets = np.array([self.in_link[k] for k in range(len(self.I))])
        # link adjacency (line graph, undirected) for congestion clusters
        adj = [set() for _ in range(self.L)]
        for k in range(len(self.I)):
            for a in range(4):
                li = self.in_link[k, a]
                for d in range(4):
                    lo = self.out_link[k, d]
                    if lo >= 0 and d != a: adj[li].add(lo); adj[lo].add(li)
        self.adj = [np.array(sorted(s_)) for s_ in adj]
        self.reset()

    def reset(self, seed=None):
        if seed is not None: self.rng = np.random.default_rng(seed)
        self.t = 0
        self.q = [deque() for _ in range(self.L)]      # entries: [ready_time, exit_side, wait_since]
        self.n = np.zeros(self.L, int)
        self.buf = np.zeros(self.L, int)                 # perimeter (outside) queues for entry links
        self.phase = np.zeros(len(self.I), int)          # 0: NS, 1: EW, 2: HOLD (all red)
        self.lost_left = np.zeros(len(self.I), int)
        self.box = [None]*len(self.I)                    # (target_link, since) blocking vehicle
        self.gate = np.ones(self.L, bool); self.ext_arr = np.zeros(self.L)
        self.cum_exit = 0; self.cum_enter = 0; self.veh_sec = 0.0; self.rejected = 0; self.cum_demand = 0
        self.block_cnt = np.zeros(self.L)                # cumulative blocked-head seconds per link
        self.served = np.zeros(self.L)                    # vehicles discharged per link (since last decision)
        self.arrived = np.zeros(self.L)

    def _sample_turn(self, link):
        """turn at downstream intersection of link -> exit side"""
        a = self.down_side[link]; hd = (a+2) % 4
        u = self.rng.random()
        if u < self.turn[0]: return (hd+3) % 4
        if u < self.turn[0]+self.turn[1]: return hd
        return (hd+1) % 4

    def _push(self, link):
        self.q[link].append([self.t + self.tff, self._sample_turn(link), -1])
        self.n[link] += 1; self.arrived[link] += 1

    def set_phase(self, k, ph):
        if ph != self.phase[k]:
            self.lost_left[k] = self.lost if ph != 2 else 0
            self.phase[k] = ph

    def step(self, lam, blocked_links=()):
        """advance one second; lam = entry arrival rate (veh/s per entry link), scalar or array"""
        rng = self.rng; Q = self.Q
        lamv = np.broadcast_to(lam, self.entries.shape)
        arr = rng.random(self.entries.size) < lamv
        ent = self.entries[arr]
        ok = self.buf[ent] < self.buf_max
        self.buf[ent[ok]] += 1; self.rejected += int((~ok).sum()); self.cum_demand += int(arr.sum())
        # admit from perimeter buffers
        self.ext_arr[ent] += 1
        for l in self.entries:
            if self.buf[l] > 0 and self.n[l] < Q and self.gate[l] and rng.random() < self.sat:
                self.buf[l] -= 1; self._push(l); self.cum_enter += 1
        # intersections
        order = rng.permutation(len(self.I))
        for k in order:
            bx = self.box[k]
            if bx is not None:   # box blocked: try to clear (driver re-routes after a long wait)
                tl, since = bx
                if self.n[tl] < Q and tl not in blocked_links:
                    self._push(tl); self.box[k] = None
                elif self.t - since > self.box_wait:
                    alt = [self.out_link[k, d] for d in range(4) if self.out_link[k, d] == -2 or
                           (self.out_link[k, d] >= 0 and self.n[self.out_link[k, d]] < Q)]
                    if alt:
                        tl2 = alt[int(rng.integers(len(alt)))]
                        if tl2 == -2: self.cum_exit += 1
                        else: self._push(tl2)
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
                    qq.popleft(); self.n[l] -= 1; self.served[l] += 1; self._push(tl)
                else:
                    self.block_cnt[l] += 1
                    if head[2] < 0: head[2] = self.t
                    if self.t - head[2] > self.reroute_wait:     # driver re-routes after long wait
                        hd = (a+2) % 4; head[1] = rng.choice([x for x in range(4) if x != a]); head[2] = self.t
                    elif rng.random() < self.p_box and tl not in blocked_links:   # enters and blocks the box
                        qq.popleft(); self.n[l] -= 1; self.served[l] += 1; self.box[k] = (tl, self.t)
                        break
        self.veh_sec += self.n.sum() + self.buf.sum() + sum(b is not None for b in self.box)
        self.t += 1

    # ---------- observation model ----------
    def observe(self, noise=1.0):
        """noisy detector counts with occupancy-dependent occlusion (Toth et al.-style)."""
        x = self.n/self.Q
        pdet = np.clip(0.95 - 0.35*noise*x**2, 0.05, 1.0)
        o = self.rng.binomial(self.n, pdet) + self.rng.normal(0, 1.0*noise, self.L)
        return np.clip(o, 0, None), pdet

    # ---------- diagnostics ----------
    def congested(self, thr=0.85): return self.n >= thr*self.Q
    def max_cluster(self, thr=0.85):
        cong = self.congested(thr); seen = np.zeros(self.L, bool); best = 0
        for s0 in np.where(cong)[0]:
            if seen[s0]: continue
            stack = [s0]; seen[s0] = True; sz = 0
            while stack:
                u = stack.pop(); sz += 1
                for v in self.adj[u]:
                    if cong[v] and not seen[v]: seen[v] = True; stack.append(v)
            best = max(best, sz)
        return best
    def gridlocked_cycles(self, thr=0.95):
        full = self.n >= thr*self.Q
        return int(full[self.cycles].all(1).sum())

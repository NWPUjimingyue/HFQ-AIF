"""Metering baselines, total time, calibration and noise tests. Usage: exp_rev.py JOBS OUT.pkl ; JOBS is a json list or a stored result (its jobs are run again); each job = dict(id, c, kw, scen, seed, noise, buf)"""
import sys, json, pickle, time, numpy as np
from gridsim import Grid
from controllers import *
import baselines2 as B2
from exp_final import ramp8, ramp3, T8, T3
SEL = pickle.load(open('out/selected.pkl', 'rb'))
g0 = Grid(); VL = int(g0.out_link[g0.iid[(2, 2)], 3]); TL = int(g0.out_link[g0.iid[(1, 1)], 1])
SC = {'ramp8': (ramp8, T8, None), 'ramp3': (ramp3, T3, None), 'stat20': (lambda t: 0.20, 7200, None), 'stat26': (lambda t: 0.26, 7200, None),
      'vinc': (lambda t: 0.14, 9000, (VL, 3600, 4200)), 'tinc': (lambda t: 0.14, 10800, (TL, 3600, 4200)),
      'clear': (lambda t: ramp8(t) if t < T8 else 0.0, T8 + 4*3600, None)}
def mk(c, g, B, kw):
    if c == 'MARL':
        import __main__, marl; __main__.MLP = marl.MLP; marl.PRESS = True
        return marl.make_policy(pickle.load(open('out/marl_net_v3.pkl', 'rb')))(g, B)
    k = dict(SEL.get(c, {})); k.update(kw or {})
    return (B2.CLS.get(c) or {'FT': FixedTime, 'MP': MaxPressure, 'MPC': MPC, 'AIF': AIF}[c])(g, B, **k)
def run(j):
    lam, T, inc = SC[j['scen']]; nz = j.get('noise', 1.0)
    g = Grid(seed=j['seed'], buf_max=j.get('buf', 10)); B = Beliefs(g, nz); ct = mk(j['c'], g, B, j.get('kw')); rec = []; cal = []; ex = 0
    I = g.internal
    for t in range(T):
        if t % DT == 0:
            o, _ = g.observe(nz); B.update(o)
            if t % 60 == 0 and j.get('cal'):
                c = np.cumsum(B.P[I], 1); lo = (c < .05).sum(1); hi = (c < .95).sum(1); n = g.n[I]
                cal.append((((n >= lo) & (n <= hi)).mean(), ((B.mu[I] - n)**2).mean(), n.mean()/g.Q, B.mu[I].mean()/g.Q, np.sqrt(B.v[I].sum())/(len(I)*g.Q)))
            ct.decide(t)
        g.step(lam(t), (inc[0],) if inc and inc[1] <= t < inc[2] else ())
        if (t+1) % 60 == 0:
            rec.append((t+1, lam(t), g.n[I].sum()/(len(I)*g.Q), (g.cum_exit-ex)*60, g.buf.sum(), g.gridlocked_cycles(), g.max_cluster(), g.n.sum())); ex = g.cum_exit
            if j['scen'] == 'clear' and t > T8 and g.n.sum() + g.buf.sum() == 0: break
    return dict(rec=np.array(rec), cal=np.array(cal), vs=g.veh_sec, exit=g.cum_exit, dem=g.cum_demand, rej=g.rejected)
if __name__ == '__main__':
    J = [j for j, _ in pickle.load(open(sys.argv[1], 'rb')).values()] if sys.argv[1].endswith('.pkl') else json.load(open(sys.argv[1])); R = {}
    for j in J:
        t0 = time.time(); r = run(j); R[j['id']] = (j, r); d = r['rec'][:, 2]
        print(j['id'], 'dens max %.2f end %.2f delay %.0f TTS/dem %.0f exit %d rej %d t %.0f' % (np.convolve(d, np.ones(5)/5, 'valid').max(), d[-5:].mean(), r['vs']/max(r['exit'], 1), r['vs']/r['dem'], r['exit'], r['rej'], time.time()-t0), flush=True)
        pickle.dump(R, open(sys.argv[2], 'wb'))

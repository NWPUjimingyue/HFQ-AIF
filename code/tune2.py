"""Validation tuning, v2: ramp breakdown load, stationary delay, and recovery from a validation incident.
Validation seeds 100-103; the validation incident closes a link (westbound out of intersection (2,2))
that differs from the test incident (eastbound out of (1,1)). Selection rule (fixed before running):
among candidates that recover in all validation incidents, maximise the mean ramp breakdown load;
candidates within 0.005 of the best are ranked by delay at lambda = 0.20."""
import numpy as np, pickle, sys, os
from run_one import run
from gridsim import Grid
from analyze_grid import smooth
VAL = [100, 101, 102, 103]
T3 = 3 * 3600; ramp = lambda t: 0.12 + 0.18 * t / T3
def lam_b(rec):
    d = smooth(rec[:, 2], 5); i = np.where(d > 0.45)[0]; return rec[i[0], 1] if len(i) else 0.30
g0 = Grid(); VLINK = int(g0.out_link[g0.iid[(2, 2)], 3])
def recovered(rec):
    t = rec[:, 0]; d = rec[:, 2]; pre = d[(t > 2400) & (t <= 3600)].mean()
    return bool(d[t > 9000 - 1800].mean() <= pre + 0.05)
cands = {'FT': [dict(green=g) for g in (20, 30, 45)],
         'MP': [dict(min_green=m) for m in (10, 20, 30, 40)],
         'MPC': [dict(xcr=x, min_green=m) for x in (0.24, 0.27, 0.30, 0.33) for m in (10, 20, 30)],
         'AIF': [dict(xcr=x, min_green=m) for x in (0.24, 0.27, 0.30) for m in (10, 20, 30)],
         'MPCx': [dict(xcr=0.33, min_green=40)] + [dict(xcr=x, min_green=m) for x in (0.36, 0.40) for m in (30, 40)],
         'AIFx': [dict(xcr=0.21, min_green=m) for m in (20, 30)],
         'AIFy': [dict(xcr=0.18, min_green=20)]}
def marl_pol(tag, press):
    import __main__, marl
    from marl import make_policy
    __main__.MLP = marl.MLP; os.environ['PRESS'] = press; marl.PRESS = (press == '1')
    return make_policy(pickle.load(open(f'out/marl_net{tag}.pkl', 'rb')))
which = sys.argv[1].split(','); res = {}
for c in which:
    lst = cands[c] if c != 'MARL' else [('v1', '', '0'), ('v3', '_v3', '1')]
    for kw in lst:
        L = []; D = []; Bk = []; R = []
        cc = c.rstrip('xy')
        for s in VAL:
            if c == 'MARL':
                pol = marl_pol(kw[1], kw[2]); a = dict(policy=pol)
            else: a = dict(ctrl_kw=kw)
            r1, _ = run(cc, ramp, T3, seed=s, record=60, **a); L.append(lam_b(r1))
            r2, g = run(cc, lambda t: 0.20, 7200, seed=s, record=60, **a); D.append(g.veh_sec / max(g.cum_exit, 1)); Bk.append(r2[-20:, 2].mean() > 0.45)
            r3, _ = run(cc, lambda t: 0.14, 9000, seed=s, record=60, incident=(VLINK, 3600, 4200), **a); R.append(recovered(r3))
        key = (cc, str(kw if c != 'MARL' else kw[0])); res[key] = (L, D, Bk, R)
        print(c, key[1], 'lam_b %.3f' % np.mean(L), np.round(L, 3), 'delay@0.20 %.0f' % np.mean(D), 'broken', sum(Bk), 'recovered %d/4' % sum(R), flush=True)
        pickle.dump(res, open(f'out/tune2_{"_".join(which)}.pkl', 'wb'))

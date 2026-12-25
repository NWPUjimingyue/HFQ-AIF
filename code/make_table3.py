"""Table 3: controller benchmark on the test seeds. Usage: python make_table3.py"""
import pickle, numpy as np
from analyze_grid import ramp_metrics
from incident_metrics import inc_metrics
ld = lambda f: pickle.load(open(f'out/{f}.pkl', 'rb'))
F1, F3 = ld('F1_a'), ld('F3_a'); R = {}
for f in ('test', 'indep', 'ttf', 'fold'):
    for p in (0, 1): R.update(ld(f'rev_{f}{p}'))
sel = lambda key: [r for k, (j, r) in sorted(R.items()) if k.rsplit('|', 1)[0] == key]
ms = lambda v, d: f'{np.nanmean(v):.{d}f}+-{np.nanstd(v):.{d}f}'
print('controller | lambda_b | lambda_r | delay (s) | served (10^3) | diverted (%) | total time I, II, III (min) | recovered | t_rec (min) | peak cluster')
for c, nm in (('FT', 'FT'), ('MP', 'MP'), ('MPC', 'MPC'), ('MARL', 'MARL'), ('PIMP', 'PI'), ('MPCabs', 'MPC-abs'), ('CCMPC', 'CC-MPC'), ('AIF', 'AIF')):
    if c in ('PIMP', 'MPCabs', 'CCMPC'):
        P = sel(c + '|ramp8'); recs = [r['rec'] for r in P]; D = [r['vs']/r['exit'] for r in P]; E = [r['exit']/1e3 for r in P]; V = [100*r['rej']/r['dem'] for r in P]; I = [r['rec'] for r in sel(c + '|tinc')]
    else:
        P = [F1[k] for k in F1 if k[0] == c]; recs = [r for r, _ in P]; D = [m['delay'] for _, m in P]; E = [m['exits']/1e3 for _, m in P]; V = [100*m['rejected'] for _, m in P]; I = [F3[k][0] for k in F3 if k[0] == c]
    M = [ramp_metrics(r) for r in recs]; lb = np.array([m['lam_b'] for m in M]); lr = np.array([m['lam_r'] for m in M])
    none = np.isnan(lb).all()
    tt = [np.mean([r['vs']/r['dem']/60 for r in sel(k)]) if sel(k) else np.nan for k in (c + '|clear', c + 'T|clear', c + 'F|clear')]
    Q = [inc_metrics(r) for r in I]; tr = np.array([q['trec'] for q in Q])/60
    print(nm, 'none' if none else ms(lb, 3), '--' if none else ms(lr, 3), ms(D, 1), ms(E, 1), ms(V, 1), '%.1f %.1f %.1f' % tuple(tt), f'{np.isfinite(tr).sum()}/{len(tr)}', '%.1f' % np.nanmean(tr), '%.1f' % np.mean([q['peakclus'] for q in Q]), sep=' | ')

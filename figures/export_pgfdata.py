"""Export the data behind Figs. 3, 5, 6, 8 and 9 as plain text tables for the PGFPlots sources.
Usage: python export_pgfdata.py DATADIR OUTDIR   (defaults: ../code/out pgfdata)"""
import sys, os, pickle, numpy as np

DAT = sys.argv[1] if len(sys.argv) > 1 else '../code/out'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'pgfdata'
os.makedirs(OUT, exist_ok=True)
ld = lambda f: pickle.load(open(f'{DAT}/{f}', 'rb'))


def write(name, header, cols, fmt='%.6g'):
    arr = np.column_stack(cols)
    with open(f'{OUT}/{name}', 'w') as fh:
        fh.write(' '.join(header) + '\n')
        for row in arr:
            fh.write(' '.join('nan' if not np.isfinite(v) else fmt % v for v in row) + '\n')
    print(name, arr.shape)


# ---------- Fig. 3(a): equilibrium load curve F(x) of the mean field (m = 2, alpha = 0.1, beta = 0.8)
th, p, h, ka = 0.05, 4, 4, 0.5
phi = lambda x: x**h/(x**h + ka**h)
F = lambda x, al, be, m: (1 - al*phi(x) - be*phi(x)**m)*(x/(x + th))/(1 - x**p)
T = np.load(f'{DAT}/theory.npy', allow_pickle=True).item()
cs = T['csd']; xp, rp, xm, rm = cs['xp'], cs['rp'], cs['xm'], cs['rm']
xg = np.linspace(1e-4, 0.985, 1200); Fx = F(xg, 0.1, 0.8, 2); dF = np.gradient(Fx, xg)
stab = dF > 0
# keep one shared point at each fold so that the solid and dashed branches meet
st = np.where(stab, xg, np.nan); un = np.where(~stab, xg, np.nan)
for i in range(1, len(xg)):
    if stab[i] != stab[i - 1]:
        un[i - 1 if stab[i - 1] else i] = xg[i - 1 if stab[i - 1] else i]
write('fig3a_curve.dat', ['rho', 'xs', 'xu'], [Fx, st, un])
xj = xg[np.argmin(np.abs(np.where(xg > xm, Fx, 9) - rp))]
xf = xg[np.argmin(np.abs(np.where(xg < xp, Fx, 9) - rm))]
write('fig3a_folds.dat', ['rp', 'xp', 'xj', 'rm', 'xm', 'xf'], [[rp], [xp], [xj], [rm], [xm], [xf]])
print('folds rho+ %.4f x+ %.4f rho- %.4f x- %.4f, jump to %.4f, fall to %.4f' % (rp, xp, rm, xm, xj, xf))

# ---------- Fig. 3(b): critical load versus belief s.d.
A = ld('theory_aif.pkl')
bsd, rc, sp_, ep_, zw, geff, nfCE, nfAIF, rh, haz = A['rc']
write('fig3b_load.dat', ['sb', 'AIF', 'CE', 'corAIF', 'corCE'], [bsd, rc['AIF'], rc['CE'], nfAIF, nfCE])
print('open-loop fold', A['folds'][1], '; AIF range %.4f-%.4f, CE range %.4f-%.4f' % (min(rc['AIF']), max(rc['AIF']), min(rc['CE']), max(rc['CE'])))

# ---------- Fig. 6(b): breakdown and recovery loads versus overlap (mean and range over realizations)
rows = []
for D in (ld('H2.pkl'), ld('H2b.pkl')):
    for f in sorted(set(k[0] for k in D)):
        reps = [D[(f, r)] for r in range(3) if (f, r) in D]
        rb = [d['fw'][np.argmax(d['fw'][:, 2] > 0.5), 0] for d in reps]
        rr = [d['bw'][np.where(d['bw'][:, 2] > 0.5)[0][0], 0] for d in reps]
        rows.append((np.mean([d['T'] for d in reps]), np.mean(rb), min(rb), max(rb), np.mean(rr), min(rr), max(rr), len(reps)))
rows = np.array(sorted(rows))
write('fig6b_overlap.dat', ['T', 'rb', 'rbmin', 'rbmax', 'rr', 'rrmin', 'rrmax', 'n'], rows.T)
print('rho_b %.3f..%.3f, rho_r %.3f..%.3f, realizations per point %s' % (rows[:, 1].min(), rows[:, 1].max(), rows[:, 4].min(), rows[:, 4].max(), sorted(set(rows[:, 7]))))

# ---------- Fig. 5(a): smallest seed that jams the network versus the upstream share
C = {**ld('rev_conserved.pkl'), **ld('rev_conserved_0.15_0.45.pkl')}
es = sorted(C)
write('fig5a_upstream.dat', ['eta', 'HO', 'PW', 'OR'], [es] + [[C[e]['thr'][m] for e in es] for m in ('HO', 'PW', 'OR')])

# ---------- Fig. 5(b): breakdown load versus Q^(-2/3)
D = {**ld('H1.pkl'), **ld('H1d.pkl')}
def rb(Q, mode):
    return np.mean([D[k][0][np.argmax(D[k][0][:, 2] > 0.5), 0] for k in D if k[0] == Q and k[1] == mode])
Qs = sorted((q for q in set(k[0] for k in D) if q is not None), reverse=True)
q = np.array(Qs, float)**(-2/3); Y = {m: np.array([rb(Q, m) for Q in Qs]) for m in ('HO', 'PW')}
write('fig5b_noise.dat', ['q', 'HO', 'PW'], [q, Y['HO'], Y['PW']])
for m in Y: print('linear fit', m, np.polyfit(q, Y[m], 1))

# ---------- Fig. 8: median network density of six controllers
def smooth(y, w=9):
    return np.convolve(y, np.ones(w)/w, mode='same')
CTRL = ['FT', 'MP', 'MPC', 'MARL', 'AIF', 'PI']
T8 = {**ld('rev_test0.pkl'), **ld('rev_test1.pkl')}
J = {**ld('rev_jinan0.pkl'), **ld('rev_jinan1.pkl')}
src = {'fig8a_ramp': {**{k: v[0] for k, v in ld('F1_a.pkl').items()}, **{('PI', s): T8['PIMP|ramp8|%d' % s][1]['rec'] for s in range(8)}},
       'fig8b_jinan': {**{k: v[0] for k, v in ld('realdemand_Jinan.pkl').items()}, **{('PI', s): J[('Jinan', 'PIMP', s)][0] for s in range(6)}}}
for tag, R in src.items():
    cols = [np.median([smooth(R[k][:, 2]) for k in sorted(R) if k[0] == c], 0) for c in CTRL]
    t = R[('FT', 0)][:, 0]/3600; step = 2
    write(tag + '.dat', ['t'] + CTRL, [t[::step]] + [y[::step] for y in cols], fmt='%.4f')

# ---------- Fig. 9(a): total time per vehicle (min) versus the set-point, mean over two validation seeds, 30-s minimum green
S = {}
for f in ('tts', 'ttx', 'ttf'):
    for p in (0, 1): S.update(ld(f'rev_{f}{p}.pkl'))
def total(c, x):
    v = [r['vs']/r['dem']/60 for j, r in S.values() if j['c'] == c and j['scen'] == 'clear' and j['seed'] in (100, 101)
         and (j.get('kw') or {}).get('xset' if c == 'PIMP' else 'xcr') == x and j['kw'].get('min_green') == 30]
    return np.mean(v) if v else np.nan
xs = [0.21, 0.24, 0.27, 0.30, 0.33, 0.36, 0.39, 0.42]
write('fig9a_setpoint.dat', ['x', 'AIF', 'MPCabs', 'PIMP'], [xs] + [[total(c, x) for x in xs] for c in ('AIF', 'MPCabs', 'PIMP')])

# ---------- Fig. 9(b): delay per completed trip (s) on the 3-h ramp versus sensing noise, mean over four seeds
Z = dict(T8)
for p in (0, 1): Z.update(ld(f'rev_indep{p}.pkl'))
def delay(c, nu):
    v = [r['vs']/r['exit'] for j, r in Z.values() if j['c'] == c and j['scen'] == 'ramp3' and j.get('noise', 1.0) == nu and 'floor' not in (j.get('kw') or {})]
    return np.mean(v) if v else np.nan
nus = [0.0, 1.0, 2.0, 2.5, 3.0]
write('fig9b_noise.dat', ['nu', 'AIF', 'CCMPC', 'MPCabs', 'PIMP'], [nus] + [[delay(c, n) for n in nus] for c in ('AIF', 'CCMPC', 'MPCabs', 'PIMP')])

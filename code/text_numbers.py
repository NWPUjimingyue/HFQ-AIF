"""Numbers quoted in Section 6 for results that the figures do not plot.
Usage: python text_numbers.py [DATADIR]   (default: out). Needs the same data files as the figure scripts."""
import sys, os, pickle, numpy as np
from scipy.special import ndtr
from scipy.ndimage import gaussian_filter1d
from scipy.stats import kendalltau
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_grid import ramp_metrics
from gridsim import Grid

DAT = sys.argv[1] if len(sys.argv) > 1 else 'out'
ld = lambda f: pickle.load(open(f'{DAT}/{f}.pkl', 'rb'))
smooth = lambda y, w=5: np.convolve(y, np.ones(w)/w, mode='same')
CTRL = ['FT', 'MP', 'MPC', 'MARL', 'AIF']

# --- Section 6.2: tightness of Theorem 1 (minimal pairwise errors by linear programming on uniform grids)
import itertools, scipy.sparse as _sp
from scipy.optimize import linprog as _linprog
def best_pairwise(n, G):
    """min over pairwise functions of max |y1...yn - f| on a uniform grid with G points per axis (lower bound)"""
    g = np.linspace(0, 1, G); pts = np.array(list(itertools.product(range(G), repeat=n)))
    pairs = list(itertools.combinations(range(n), 2)); nv = len(pairs)*G*G + 1; P = len(pts); tgt = np.prod(g[pts], axis=1)
    rows, cols, vals = [], [], []
    for pi, (a, b) in enumerate(pairs):
        idx = pi*G*G + pts[:, a]*G + pts[:, b]; rows += [np.arange(P), P + np.arange(P)]; cols += [idx, idx]; vals += [np.ones(P), -np.ones(P)]
    rows += [np.arange(2*P)]; cols += [np.full(2*P, nv - 1)]; vals += [-np.ones(2*P)]
    A = _sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(2*P, nv))
    c = np.zeros(nv); c[-1] = 1
    return _linprog(c, A_ub=A, b_ub=np.r_[tgt, -tgt], bounds=[(None, None)]*(nv - 1) + [(0, None)], method='highs').fun
print('minimal pairwise errors (lower bounds):', {n: round(best_pairwise(n, G), 4) for n, G in [(3, 13), (4, 9), (5, 6), (6, 5)]})

# --- Section 6.2: mean field (theory.npy from theory_numerics.py)
T = np.load(f'{DAT}/theory.npy', allow_pickle=True).item()
for m in [1, 2, 3, 4]:
    ph = T['phase'][m]; ok = ph['W'] > 0; o = np.argsort(ph['W'][ok])
    print('mean field m=%d: cusp (beta, rho) = (%.3f, %.3f); throughput collapse at hysteresis width 0.2: %.2f'
          % (m, T['cusp'][m][0], T['cusp'][m][2], np.interp(0.2, ph['W'][ok][o], ph['D'][ok][o])))

cs = T['csd']
print('relaxation-time exponent %.3f; ghost-time exponent near the fold %.3f' % (np.polyfit(np.log(cs['eps']), np.log(cs['tau']), 1)[0], np.polyfit(np.log(cs['eps'][:8]), np.log(cs['tg'][:8]), 1)[0]))

# --- Section 6.2: closed-loop theory (theory_aif.pkl from theory_aif2.py)
A = ld('theory_aif'); sds, mn, mf, mce = A['margin']
# Lemma 2(iii) with the occupancy-dependent drift zeta(x) = Delta (rho psi - s cbar), as in theory_aif2.py
from scipy.optimize import brentq
from scipy.special import ndtri
_th, _p, _h, _ka, _al, _be, _m = 0.05, 4, 4, 0.5, 0.1, 0.8, 2
_phi = lambda x: np.clip(x, 0, 1)**_h/(np.clip(x, 0, 1)**_h + _ka**_h)
_psi = lambda x: 1 - np.clip(x, 0, 1)**_p
_cs = lambda x: (1 - _al*_phi(x) - _be*_phi(x)**_m)*x/(x + _th)
_xx = np.linspace(1e-4, 0.995, 20001); _Fx = _cs(_xx)/_psi(_xx); _d = np.diff(_Fx)
_xp = _xx[np.where((_d[:-1] > 0) & (_d[1:] <= 0))[0][0] + 1]
_Delta, _omega, _rho = 0.25, 0.08, 0.80; _xcr = _xp - 0.015; _zw = ndtri(np.exp(-_omega))
_zeta = lambda x: _Delta*(_rho*_psi(x) - _cs(x)); _dz = lambda x: (_zeta(x + 1e-6) - _zeta(x - 1e-6))/2e-6
_xth = np.array([brentq(lambda x: x + _zeta(x) - (_xcr - _zw*sd), 0.05, 0.45) for sd in sds])
print('AIF margin: max deviation from Lemma 2(iii) %.5f; local slope %.2f to %.2f (z_omega %.2f); CE margin %.3f'
      % (np.abs(mn - (_xcr - _xth)).max(), _zw/(1 + _dz(_xth[0])), _zw/(1 + _dz(_xth[-1])), _zw, np.mean(mce)))

# --- Section 6.3: seeded jams and noise (H1, H1c, H1d from exp_hyper.py, exp_hyper_extra.py)
H1c = ld('H1c'); D1 = dict(ld('H1')); D1.update(ld('H1d') if os.path.exists(f'{DAT}/H1d.pkl') else {})
for mode in ['HO', 'PW']:
    for rho in [0.70, 0.78]:
        ns = sorted(set(k[2] for k in H1c if k[0] == mode and k[1] == rho)); y = np.array([np.mean(H1c[(mode, rho, n)]) for n in ns])
        print('seeded jam %s rho=%.2f: critical seed fraction %.2f' % (mode, rho, ns[int(np.argmax(y > 0.5))]/1000))
def loads(Q, mode):
    out = []
    for k in [k for k in D1 if k[0] == Q and k[1] == mode]:
        fw, bw = D1[k]; out.append((fw[np.argmax(fw[:, 2] > 0.5), 0], bw[np.where(bw[:, 2] > 0.5)[0][0], 0]))
    return np.array(out)
Qs = sorted([q for q in set(k[0] for k in D1) if q is not None], reverse=True); rp = 0.8471
for mode in ['HO', 'PW']:
    b = np.array([loads(Q, mode)[:, 0].mean() for Q in Qs]); x = np.array([Q**(-2/3) for Q in Qs])
    print('%s: breakdown loads %s for Q=%s; linear fit in Q^-2/3: slope %.2f, intercept %.3f' % (mode, np.round(b, 3), Qs, *np.polyfit(x, b, 1)))

# --- Section 6.4: overlap (H2, H2b from exp_hyper.py) and finite-size scaling (H3 from exp_fss.py)
for D in (ld('H2'), ld('H2b')):
    for f in sorted(set(k[0] for k in D)):
        reps = [D[(f, r)] for r in range(3) if (f, r) in D]
        line = 'overlap T=%.2f: largest jump %.2f' % (np.mean([d['T'] for d in reps]), np.mean([np.max(np.diff(d['fw'][:, 2])) for d in reps]))
        if 'ratio' in reps[0]:
            line += ', excess joint spillback %.2f, co-member correlation %.3f' % (np.mean([d['ratio'] for d in reps]) - 1, np.mean([d['corrx'] for d in reps]))
        print(line)
res, life = ld('H3')
for beta in (0.8, 0.15):
    print('FSS beta=%.2f: mean largest jump by N' % beta, [round(float(np.mean([np.max(np.diff(res[k][:, 2])) for k in res if k[0] == beta and k[1] == N])), 3) for N in [250, 500, 1000, 2000, 4000]])
for N in sorted(life):
    d_ = np.array(life[N]); print('FSS breakdown time N=%d: mean %.1f, CV %.2f' % (N, d_.mean(), d_.std()/d_.mean()))

# --- Sections 6.5 and 6.6: grid ramp and stationary demand (F1_a, F2_a from exp_final2.py)
F1, F2 = ld('F1_a'), ld('F2_a'); t = F1[('FT', 0)][0][:, 0]/3600
for c in CTRL:
    M = [ramp_metrics(F1[(c, s)][0]) for s in range(8)]
    lb = np.array([m['lam_b'] for m in M]); lr = np.array([m['lam_r'] for m in M])
    Y = np.median(np.array([smooth(F1[(c, s)][0][:, 3], 9)/1000 for s in range(8)]), 0)
    print('%s ramp: lambda_b %.3f +- %.3f, lambda_r %.3f +- %.3f; median outflow peak %.1f (1-4 h), mean %.1f (4-5.5 h) x10^3 veh/h'
          % (c, np.nanmean(lb), np.nanstd(lb), np.nanmean(lr), np.nanstd(lr), Y[(t > 1) & (t < 4)].max(), Y[(t > 4) & (t < 5.5)].mean()))
for c in CTRL:
    for l in [0.20, 0.23, 0.26]:
        ks = [k for k in F2 if k[0] == c and k[1] == l]
        print('%s stationary lambda=%.2f: delay %.0f s, served %.2f x10^3 veh/h' % (c, l, np.mean([F2[k][1]['delay'] for k in ks]), np.mean([F2[k][0][len(F2[k][0])//2:, 3].mean()/1000 for k in ks])))
g = Grid()
for c in ['FT', 'AIF']:
    LN = F1[(c, 0)][1]['links'][:, g.internal]/g.Q; tt = np.linspace(0, 8, LN.shape[0]); full = (LN > 0.9).sum(1); on = np.where(full >= 5)[0]
    print('%s seed 0: at most %d internal links above 0.9; at least 5 such links from %s to %s h' % (c, full.max(), *(np.round(tt[[on[0], on[-1]]], 1) if len(on) else ('-', '-'))))

# --- Section 6.7: sensing noise (F4) and early warning (F1_a)
F4 = ld('F4')
def lamb3(rec):
    d = smooth(rec[:, 2], 5); i = np.where(d > 0.45)[0]; return rec[i[0], 1] if len(i) else np.nan
for v in ['MP', 'MPC', 'AIF-noamb', 'AIF']:
    print('noise %s: breakdown load by nu' % v, [round(float(np.mean(np.where(np.isnan(lb := np.array([lamb3(F4[(v, nz, s)][0]) for s in range(4) if (v, nz, s) in F4])), 0.30, lb))), 3) for nz in [0.0, 1.0, 2.0, 3.0]])
W, tt = 30, np.arange(-150, -3)
def ews(rec, ib):
    d = rec[:, 2]; r = d - gaussian_filter1d(d, 10); out = np.full(len(tt), np.nan)
    for q, dt in enumerate(tt):
        j = ib + dt
        if j - W >= 0: w = r[j - W:j]; out[q] = np.corrcoef(w[:-1], w[1:])[0, 1]
    return out
for c in CTRL:
    tl = []
    for s in range(8):
        ib = np.where(smooth(F1[('FT' if c == 'AIF' else c, s)][0][:, 2], 5) > 0.45)[0]
        if len(ib): a = ews(F1[(c, s)][0], ib[0]); ok = ~np.isnan(a); tl.append(kendalltau(tt[ok], a[ok])[0])
    print('early warning %s: Kendall tau %.2f' % (c, np.mean(tl)))

# --- Section 6.7: ablation at nu = 1 (F5 from exp_final2.py; runs without breakdown are counted at 0.30)
F5 = ld('F5')
def _lamb3(rec):
    d = smooth(rec[:, 2], 5); i = np.where(d > 0.45)[0]; return rec[i[0], 1] if len(i) else np.nan
for v in ['AIF', 'no-ambiguity', 'no-belief-variance', 'no-HO-risk', 'penalty-only', 'no-gating']:
    ks = [k for k in F5 if k[0] == v]; lb = np.array([_lamb3(F5[k][0]) for k in ks])
    print('ablation %-18s breakdown load %s (mean %.3f), mean delay %.0f s' % (v, np.round(lb, 3), np.nanmean(np.where(np.isnan(lb), 0.30, lb)), np.mean([F5[k][1]['delay'] for k in ks])))

# --- Section 6.8: real networks (real_det_*, real_stoch_* from exp_real.py) and recorded demand (realdemand_* from exp_realdemand.py)
for nm in ['Friedrichshain', 'Prenzlauerberg', 'Tiergarten', 'Mitte']:
    Dn = ld('real_det_' + nm); ex = (Dn['PW']['X'] - Dn['HO']['X']).mean(1)*100
    line = '%s: max mean excess of PW %.1f %% of storage; jammed movements at kappa=3: HO %.1f %%, PW %.1f %%' % (nm, ex.max(), (Dn['HO']['X'][-1] > 0.7).mean()*100, (Dn['PW']['X'][-1] > 0.7).mean()*100)
    if os.path.exists(f'{DAT}/real_stoch_{nm}.pkl'):
        st = ld('real_stoch_' + nm); det = np.array(st['kb'][(None, 0)]); Qr = sorted(q for q in set(k[0] for k in st['kb']) if q)
        m_ = [np.mean([(det - np.array(st['kb'][k])).mean() for k in st['kb'] if k[0] == Q]) for Q in Qr]
        line += '; noise-advance exponent %.2f' % -np.polyfit(np.log(Qr), np.log(m_), 1)[0]
    print(line)
_ex, _cos = [], {'HO': [], 'PW': []}
for nm in ['Friedrichshain', 'Prenzlauerberg', 'Tiergarten', 'Mitte']:
    Dn = ld('real_det_' + nm)
    for mode in ['HO', 'PW']:
        for j in Dn[mode]['jumps']:
            if (j['dx'] > 0.25).sum() == 0: continue
            _cos[mode].append(j['cos'])
            sc = np.array(j['sc']); ok = sc[:, 1] < 0
            if mode == 'HO' and ok.sum() >= 3: _ex.append(np.polyfit(np.log(sc[ok, 0]), np.log(-sc[ok, 1]), 1)[0])
print('real networks: %d resolved HO steps, median spectral-abscissa exponent %.2f; median mode alignment HO %.2f, PW %.2f'
      % (len(_ex), np.median(_ex), np.median(_cos['HO']), np.median(_cos['PW'])))
for ds, lab in [('Jinan', 'J1'), ('Jinan2500', 'J2'), ('Jinan2000', 'J3')]:
    R = ld('realdemand_' + ds)
    for c in CTRL:
        S = [R[k] for k in R if k[0] == c]
        lb = np.array([ramp_metrics(r[0])['lam_b'] for r in S]); lr = np.array([ramp_metrics(r[0])['lam_r'] for r in S])
        print('%s %s: kappa_b %.2f, kappa_r %.2f, served %.1f x10^3, diverted %.1f %%' % (lab, c, np.nanmean(lb) if np.any(~np.isnan(lb)) else np.nan,
              np.nanmean(lr) if np.any(~np.isnan(lr)) else np.nan, np.mean([r[1]['exit'] for r in S])/1000, 100*np.mean([r[1]['rejected']/r[1]['demand'] for r in S])))

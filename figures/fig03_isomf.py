"""Fig. 3: irreducible (HO) versus pairwise coupling with identical mean field (PW).
Usage: python fig03_isomf.py OUTDIR [DATADIR]; needs H1.pkl, H1c.pkl, H1d.pkl, snap.pkl (exp_hyper.py, exp_hyper_extra.py, exp_snap.py)."""
import sys, pickle, os, numpy as np, matplotlib.pyplot as plt, networkx as nx
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from figstyle import *
setup()
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
DAT = sys.argv[2] if len(sys.argv) > 2 else 'out'
ld = lambda f: pickle.load(open(f'{DAT}/{f}.pkl', 'rb'))
H1, H1c, S = ld('H1'), ld('H1c'), ld('snap')
D = dict(H1); D.update(ld('H1d') if os.path.exists(f'{DAT}/H1d.pkl') else {})
rp, rm = 0.8471, 0.4900
def agg(Q, mode):
    reps = [k for k in D if k[0] == Q and k[1] == mode]
    return D[reps[0]][0][:, 0], np.mean([D[k][0][:, 2] for k in reps], 0), np.mean([D[k][1][:, 2] for k in reps], 0)
def loads(Q, mode):
    out = []
    for k in [k for k in D if k[0] == Q and k[1] == mode]:
        fw, bw = D[k]; out.append((fw[np.argmax(fw[:, 2] > 0.5), 0], bw[np.where(bw[:, 2] > 0.5)[0][0], 0]))
    return np.array(out)
Qs = sorted([q for q in set(k[0] for k in D) if q is not None], reverse=True)

fig = plt.figure(figsize=(TW, 2.05))
axs = [fig.add_axes([0.02, 0.02, 0.43, 0.86]), fig.add_axes([0.47, 0.02, 0.43, 0.86])]
for q, s_ in enumerate(['(a)', '(b)']):
    fig.text(0.47*q, 0.975, s_, fontsize=9, fontweight='bold', va='top')
# (a), (b) seeded jam on an illustrative hypergraph (N = 100, 12 seeds, rho = 0.78, Q = 200)
d0 = S['seed_HO']; tri, pairs, N = d0['tri'], d0['pairs'], 100
G = nx.Graph(); G.add_nodes_from(range(N)); G.add_edges_from([(a, b) for t in tri for a in t for b in t if a < b]); G.add_edges_from(map(tuple, pairs))
pos = nx.spring_layout(G, seed=2, k=0.16, iterations=200); P = np.array([pos[i] for i in range(N)])
P = (P - P.min(0))/(P.max(0) - P.min(0))
for ai, mode in enumerate(['HO', 'PW']):
    ax = axs[ai]; ax.set_xticks([]); ax.set_yticks([])
    for sp_ in ax.spines.values(): sp_.set_visible(False)
    d = S['seed_' + mode]; X, t = d['X'], d['t']
    for ci, ti in enumerate([1, len(t) - 1]):
        Q_ = P*np.array([0.46, 0.80]) + np.array([0.02 + 0.52*ci, 0.06])
        ax.add_collection(LineCollection([Q_[[a, b]] for tt in tri for a, b in [(tt[0], tt[1]), (tt[1], tt[2]), (tt[0], tt[2])]], colors='#B4B9C0', linewidths=0.35, zorder=1))
        ax.add_collection(LineCollection([Q_[list(p)] for p in pairs], colors='#7A8089', linewidths=0.35, zorder=1))
        x = X[ti]
        sc = ax.scatter(Q_[:, 0], Q_[:, 1], c=x, cmap=OCC, vmin=0, vmax=1, s=9, linewidths=0.35, edgecolors='k', zorder=3, clip_on=False)
        ax.scatter(Q_[d['idx'], 0], Q_[d['idx'], 1], s=30, facecolors='none', edgecolors='k', linewidths=0.8, zorder=4, clip_on=False)
        ax.text(0.25 + 0.52*ci, 0.93, r'$t=%d$, $f_{\rm jam}=%.2f$' % (t[ti], (x > 0.7).mean()), ha='center', fontsize=7.5, transform=ax.transAxes)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.0)
    ax.set_title(mode, fontsize=8.5, pad=2)
cax = fig.add_axes([0.925, 0.14, 0.013, 0.66])
cb = fig.colorbar(sc, cax=cax, orientation='vertical'); cb.set_ticks([0, 0.5, 1]); cb.ax.tick_params(direction='in', length=2, pad=1.5)
cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face")  # vector colour bar without seams
cb.set_label(r'occupancy $x_i$', labelpad=2, fontsize=8)

fig.savefig(f'{OUT}/fig3_isomf.pdf', dpi=600, backend='pgf')
fig.savefig(f'{OUT}/fig3_isomf.png', dpi=300)
for Q in [None] + Qs:
    for mode in ['HO', 'PW']:
        l = loads(Q, mode); print(Q, mode, 'b %.3f r %.3f' % (l[:, 0].mean(), l[:, 1].mean()))
for mode in ['HO', 'PW']:
    for rho in [0.70, 0.78]:
        ns = sorted(set(k[2] for k in H1c if k[0] == mode and k[1] == rho)); y = [np.mean(H1c[(mode, rho, n)]) for n in ns]
        print(mode, rho, 'threshold seed (first f>0.5):', ns[int(np.argmax(np.array(y) > 0.5))]/1000)

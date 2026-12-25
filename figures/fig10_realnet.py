"""Fig. 10: nuclei of the first six breakdowns of the minimal branch (HO) on the Friedrichshain network of Berlin
(Transportation Networks for Research), with conflict areas. Numbers give the order of the breakdowns.
Usage: python fig10_realnet.py OUTDIR [DATADIR]; needs real_det_Friedrichshain.pkl (exp_real.py)."""
import sys, pickle, numpy as np, matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from figstyle import *
setup()
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
DAT = sys.argv[2] if len(sys.argv) > 2 else 'out'
nm = 'Friedrichshain'
D = pickle.load(open(f'{DAT}/real_det_{nm}.pkl', 'rb'))
S = D['S']; xy = S['xy']; a, b = S['a'], S['b']
J = [j for j in D['HO']['jumps'] if (j['dx'] > 0.25).sum() > 0][:6]

fig = plt.figure(figsize=(0.73*CW, 2.80))
ax = fig.add_axes([0.01, 0.135, 0.98, 0.86])
seg = np.stack([xy[a], xy[b]], 1); ok = np.isfinite(seg).all((1, 2))
ax.add_collection(LineCollection(seg[ok], colors='#8E949C', linewidths=0.7, zorder=1))
inc = np.bincount(b, minlength=len(xy)); cnode = np.where(inc >= 3)[0]
ax.plot(xy[cnode, 0], xy[cnode, 1], 's', ms=2.4, mfc=C['grey'], mec=C['grey'], mew=0.3, zorder=2, lw=0)
span = np.nanmax(xy[a, 0]) - np.nanmin(xy[a, 0])
for q, j in enumerate(J):
    idx = np.where(j['dx'] > 0.25)[0]
    ax.add_collection(LineCollection(seg[idx], colors=C['red'], linewidths=2.6, zorder=3))
    mid = np.nanmean(seg[idx].mean(1), 0)
    ax.text(mid[0] + 0.035*span, mid[1] + 0.02*span, str(q + 1), fontsize=7.5, fontweight='bold', color=C['red'], ha='left', va='bottom', zorder=6,
            path_effects=[pe.withStroke(linewidth=2.2, foreground='white')])
ax.set_xlim(np.nanmin(xy[a, 0]) - 0.03, np.nanmax(xy[a, 0]) + 0.06); ax.set_ylim(np.nanmin(xy[a, 1]) - 0.03, np.nanmax(xy[a, 1]) + 0.04)
ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
h = [Line2D([], [], color=C['red'], lw=2.6), Line2D([], [], color=C['grey'], marker='s', ms=2.4, lw=0), Line2D([], [], color='#8E949C', lw=0.7)]
ax.legend(h, ['breakdown nucleus (order)', 'conflict area', 'link'], loc='upper center', bbox_to_anchor=(0.5, -0.01), fontsize=7, ncols=2,
          handlelength=1.4, columnspacing=0.9, handletextpad=0.4, labelspacing=0.25)

fig.savefig(f'{OUT}/fig10_realnet.pdf', dpi=600, backend='pgf')
fig.savefig(f'{OUT}/fig10_realnet.png', dpi=300)

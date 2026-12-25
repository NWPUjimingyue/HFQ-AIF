"""Fig. 6: link occupancy of the signalized grid under the 8-h demand ramp (FT versus AIF).
Usage: python fig06_grid.py OUTDIR [DATADIR]; needs F1_a.pkl (exp_final2.py F1) and gridsim.py."""
import sys, os, pickle, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from figstyle import *
setup()
OUT = sys.argv[1] if len(sys.argv) > 1 else '.'
DAT = sys.argv[2] if len(sys.argv) > 2 else 'out'
sys.path.insert(0, os.path.dirname(os.path.abspath(DAT)))
from gridsim import Grid
F1 = pickle.load(open(f'{DAT}/F1_a.pkl', 'rb')); g = Grid(); T8 = 8*3600
P = {k: (c, -r) for k, (r, c) in enumerate(g.I)}
def seg(l):
    if g.is_entry[l]:
        d = g.down_int[l]; a = g.down_side[l]; (x1, y1) = P[d]; off = {0: (0, 0.55), 1: (0.55, 0), 2: (0, -0.55), 3: (-0.55, 0)}[a]
        x0, y0 = x1 + off[0], y1 + off[1]
    else:
        (x0, y0), (x1, y1) = P[g.up_int[l]], P[g.down_int[l]]
    dx, dy = x1 - x0, y1 - y0; L = np.hypot(dx, dy); nx_, ny_ = -dy/L*0.09, dx/L*0.09
    return [(x0 + nx_ + dx*0.13, y0 + ny_ + dy*0.13), (x1 + nx_ - dx*0.13, y1 + ny_ - dy*0.13)]
SEG = [seg(l) for l in range(g.L)]
times = [2.75, 4.65, 5.70]

fig = plt.figure(figsize=(TW, 1.75))
gs = fig.add_gridspec(1, 2, wspace=0.27, left=0.07, right=0.925, top=0.86, bottom=0.17)
# (a), (b) link occupancy at three times (seed 0); hatched polygons: spilled cycles (all links >= 85% of storage)
for ri, (c, lab) in enumerate([('FT', '(a)'), ('AIF', '(b)')]):
    sub = gs[0, ri].subgridspec(1, 3, wspace=0.05)
    rec, out = F1[(c, 0)]; LN = out['links']; tt = rec[:, 0]/3600
    for ci, th in enumerate(times):
        ax = fig.add_subplot(sub[0, ci]); ax.axis('off'); ax.set_aspect('equal')
        i = np.argmin(abs(tt - th)); n = LN[i]; x = n/g.Q; full = n >= 0.85*g.Q
        for cy in g.cycles:
            if full[cy].all():
                pts = np.array([np.mean(SEG[l], 0) for l in cy])
                ax.add_patch(Polygon(pts, closed=True, fc='none', ec=C['red'], hatch='/////', lw=0.6, zorder=1))
        ax.add_collection(LineCollection(SEG, colors=OCC(x), linewidths=2.1, zorder=2))
        for k, (px, py) in P.items():
            ax.add_patch(Rectangle((px - 0.1, py - 0.1), 0.2, 0.2, color='#3F4650', lw=0, zorder=3))
        ax.set_xlim(-0.75, 3.75); ax.set_ylim(-3.75, 0.75)
        ax.set_title(r'$t=%.2f$ h' % th, fontsize=7.5, pad=1.5)
        nsp = sum(full[cy].all() for cy in g.cycles)
        ax.text(0.5, -0.04, r'$\bar x=%.2f$, %d spilled' % (x[g.internal].mean(), nsp), transform=ax.transAxes, ha='center', va='top', fontsize=7)
        if ci == 0:
            fig.text(ax.get_position().x0 - 0.045, ax.get_position().y1 + 0.03, lab, fontsize=9, fontweight='bold', va='bottom')
            ax.text(-0.09, 0.5, c, transform=ax.transAxes, rotation=90, ha='center', va='center', fontsize=8.5)

# colour scale of the snapshots
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
pos_ = fig.axes[-1].get_position(); cax = fig.add_axes([0.94, pos_.y0 + 0.02, 0.012, pos_.height - 0.04])
cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=OCC), cax=cax); cb.set_label('link occupancy', labelpad=2); cb.ax.tick_params(direction='in', length=2.5)
cb.solids.set_rasterized(False); cb.solids.set_edgecolor("face")  # vector colour bar without seams
cb.set_ticks([0, 0.5, 1])

fig.savefig(f'{OUT}/fig6_grid.pdf', dpi=600, backend='pgf')
fig.savefig(f'{OUT}/fig6_grid.png', dpi=300)

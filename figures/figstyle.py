"""Common figure style for the HFQ-AIF manuscript (Elsevier 5p, Times-type fonts, boxed axes)."""
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

TW = 6.50   # text width (in), elsarticle 3p single column
CW = 3.46   # column width (in)

# muted formal palette (deep, low-saturation tones; no green); every series also has its own marker
C = dict(blue='#1F4E79', orange='#B8622B', purple='#5E3C78', red='#9B1C31', grey='#3F4650',
         lblue='#4C80B0', dblue='#16324F', gold='#B08A2E', black='#000000', mid='#868B93')
FILL = dict(lblue='#7F9FC2', orange='#CC8F68')   # solid fills for schematic regions (no transparency)
CTRL = ['FT', 'MP', 'MPC', 'MARL', 'AIF']
CC = dict(FT=C['grey'], MP=C['blue'], MPC=C['gold'], MARL=C['purple'], AIF=C['red'])
CM = dict(FT='o', MP='s', MPC='^', MARL='v', AIF='D')
CLS = dict(FT='-', MP='-', MPC='-', MARL='-', AIF='-')
MODE = dict(HO=C['blue'], PW=C['orange'])
MMK = dict(HO='o', PW='s')
ORDC = [C['blue'], C['orange'], C['purple'], C['red'], C['gold'], C['grey']]

# occupancy colour map: one navy hue, monotone in lightness, so it also reads in greyscale
OCC = LinearSegmentedColormap.from_list('occ', ['#B3C9E0', '#7DA3CA', '#4A7AAB', '#275A8A', '#143A63'])


def setup():
    mpl.rcParams.update({
        'font.family': 'serif', 'font.serif': ['Liberation Serif', 'Times New Roman', 'TeX Gyre Termes', 'DejaVu Serif'],
        'mathtext.fontset': 'stix', 'font.size': 8.5, 'axes.titlesize': 8.5, 'axes.labelsize': 8.5,
        'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5, 'legend.frameon': False,
        'axes.linewidth': 0.7, 'xtick.major.width': 0.7, 'ytick.major.width': 0.7,
        'xtick.minor.width': 0.5, 'ytick.minor.width': 0.5, 'xtick.major.size': 3.0, 'ytick.major.size': 3.0,
        'xtick.minor.size': 1.8, 'ytick.minor.size': 1.8, 'xtick.direction': 'in', 'ytick.direction': 'in',
        'xtick.top': True, 'ytick.right': True, 'lines.linewidth': 1.15, 'lines.markersize': 4.0,
        'lines.markeredgewidth': 0.8, 'savefig.dpi': 600, 'figure.dpi': 150, 'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.03, 'axes.grid': False, 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'legend.handlelength': 2.0, 'legend.borderaxespad': 0.4, 'legend.handletextpad': 0.5,
        'legend.labelspacing': 0.3, 'axes.labelpad': 2.5, 'hatch.linewidth': 0.6,
        'image.interpolation': 'nearest', 'axes.unicode_minus': True,
        # PDF output goes through the PGF backend, so LaTeX (txfonts, the manuscript font) typesets every label
        'pgf.texsystem': 'pdflatex', 'pgf.rcfonts': False,
        'pgf.preamble': r'\usepackage{amsmath}\usepackage{txfonts}'})


def label(ax, s, x=-0.2, y=1.02):
    """bold panel letter (a), (b), ... outside the top-left corner"""
    ax.text(x, y, s, transform=ax.transAxes, fontsize=9.5, fontweight='bold', va='bottom', ha='left')


def smooth(y, w=5):
    k = np.ones(w) / w
    return np.convolve(y, k, mode='same')

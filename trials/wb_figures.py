#!/usr/bin/env python3
"""WB W4 pictures (trials/wb_prestated.md section 7; Amendment 1.10). Reported; never criteria.

What this draws, from half-A documents and the reference field F only (half B is not read
  before W5):
  wb_01_telescope.png   F's 50/80/95% HDR contours on the (H, S) plane, with the half-A AI and
                        matched-human paper means (pooled, and one panel per discipline with >= 5
                        half-A C1 pairs); the example pairs also get their own 80% HDR (pooled).
  wb_02_spoken.png      C5: one arrow per half-A C1 paper from its ph mean to its spoken mean,
                        on (H, S) and on (H, M).
  wb_03_ridgelines.png  per-axis window KDEs (Sheather-Jones bandwidth) of F, AI and human, and
                        the MM supporting map (PRF occupancy_mean against burst_share).
  wb_04_paths3d.png     the 3-D (H, S, M) stride path of one C1 pair per discipline (>= 5 pairs).
  wb_05_recurrence.png  recurrence plots (K8 settings: RR 10%) of the same pairs.
Example pairs (section 7): per discipline, the pair whose difference s(AI) - s(human) on the
  winning (H, S) score lies nearest the discipline's median difference (ties: first id). With no
  (H, S) winner, the score is B0's comparator, the largest |d| of z_H, z_S and dHS.

    ../.venv/bin/python wb_figures.py          # after wb_screen.py
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402
import wb_core as wb  # noqa: E402
from seam_hsm3d import GRID, INK, MUTED, SURFACE  # noqa: E402
FIG = wb.gc.ROOT / 'trials' / 'figures'
AI_C, HU_C = '#eb6834', '#2a78d6'           # validated pair (dataviz validator, light)
AI_M, HU_M = '^', 'o'
MIN_PAIRS = 5
plt.rcParams.update({'font.size': 8, 'axes.edgecolor': GRID, 'axes.labelcolor': INK,
                     'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.facecolor': SURFACE,
                     'figure.facecolor': SURFACE, 'savefig.facecolor': SURFACE})


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.grid(color=GRID, lw=0.5)
    ax.set_axisbelow(True)


def _phi_deriv(x, r):
    phi = np.exp(-x * x / 2) / np.sqrt(2 * np.pi)
    if r == 4:
        return (x ** 4 - 6 * x ** 2 + 3) * phi
    return (x ** 6 - 15 * x ** 4 + 45 * x ** 2 - 15) * phi


def sj_bandwidth(x, bins=1024):
    """Two-stage direct plug-in (Sheather-Jones; Wand & Jones 1995, 3.6), binned functionals."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    sd = min(x.std(ddof=1), (np.subtract(*np.percentile(x, [75, 25]))) / 1.349) or x.std()
    c, e = np.histogram(x, bins=bins)
    b = (e[:-1] + e[1:]) / 2
    D = b[:, None] - b[None, :]
    W = c[:, None] * c[None, :]

    def psi(r, g):
        return (W * _phi_deriv(D / g, r)).sum() / (n * n * g ** (r + 1))
    psi8 = 105 / (32 * np.sqrt(np.pi) * sd ** 9)
    g1 = (2 * 15 / np.sqrt(2 * np.pi) / (psi8 * n)) ** (1 / 9)
    psi6 = psi(6, g1)
    g2 = (-2 * 3 / np.sqrt(2 * np.pi) / (psi6 * n)) ** (1 / 7)
    psi4 = psi(4, g2)
    return (1 / (2 * np.sqrt(np.pi)) / (psi4 * n)) ** (1 / 5)


def kde_line(x, grid, h):
    x = x[np.isfinite(x)]
    c, e = np.histogram(x, bins=len(grid) - 1, range=(grid[0], grid[-1]))
    step = e[1] - e[0]
    y = ndimage.gaussian_filter1d(c.astype(float), h / step, mode='constant')
    return (e[:-1] + e[1:]) / 2, y / (y.sum() * step)


def example_pairs(A, T, score):
    t = T[(T.variant == 'ph')]
    a = t[t.role == 'ai'].set_index('pair')[score]
    h = t[t.role == 'match'].set_index('pair')[score]
    diff = (a - h).dropna()
    out = {}
    for disc, g in A.groupby('discipline'):
        if len(g) < MIN_PAIRS:
            continue
        dd = diff.reindex(sorted(g.ai)).dropna()
        if not len(dd):
            continue
        out[disc] = (dd - dd.median()).abs().idxmin()
    return out


def hdr_levels(ref, masses=(0.95, 0.80, 0.50)):
    P = ref.pool[:, :2]
    dens = ref.density(P[np.isfinite(P).all(1)])
    return [float(np.quantile(dens, 1 - m)) for m in masses]


def contour_field(ax, ref, levels, raw=True):
    dens, origin, step = ref.grid
    gx = origin[0] + step[0] * np.arange(dens.shape[0])
    gy = origin[1] + step[1] * np.arange(dens.shape[1])
    if raw:
        gx, gy = gx * ref.sd[0], gy * ref.sd[1]
    ax.contour(gx, gy, dens.T, levels=sorted(levels), colors=[MUTED], linewidths=[0.6, 0.9, 1.3],
               linestyles=['dotted', 'dashed', 'solid'])


def robust_lims(xs, ys, pad=0.06):
    """Axis limits over the central 99% of the points; returns limits and an off-scale test."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    lx, hx = np.nanpercentile(xs, [0.5, 99.5])
    ly, hy = np.nanpercentile(ys, [0.5, 99.5])
    px, py = (hx - lx) * pad, (hy - ly) * pad
    xl, yl = (lx - px, hx + px), (ly - py, hy + py)
    return xl, yl, lambda x, y: not (xl[0] <= x <= xl[1] and yl[0] <= y <= yl[1])

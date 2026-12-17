#!/usr/bin/env python3
"""Pictures of the lab pilot (wb_lab_prestated.md, 5.4): the paired-difference figure and three maps.

  figures/wb_lab_01_pairs.png   every set, both stages, all seven readings
  WB_LAB_MAPS.html              one map per laboratory: the paper nearest its laboratory's median on M and
                                adjusted Coverage (SD over the pilot's AI papers, from PDF; ties to the
                                lower id). A long paper shows the segment nearest its own mean on M, a
                                choice the pre-statement did not cover. Descriptive.

    python trials/wb_lab_figures.py
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import wb_lab_pilot as w
from wb_lab_pilot import RES
NAME = {'level_H': 'Word-Class Entropy (H), bits', 'level_S': 'Local Combinatorial Entropy (S), bits',
        'level_M': 'Schema Recurrence (M)', 'occupancy_mean': 'Coverage, raw', 'occupancy_mean_z': 'Coverage, adjusted',
        'burst_share': 'Clustering, raw', 'burst_share_z': 'Clustering, adjusted'}
COL = {'goo': '#1d4ed8', 'ant': '#15803d', 'oai': '#c2410c'}


def figure(M):
    A, B = (pd.read_csv(RES / f'wb_lab_pairs_stage{i}_ph.csv').set_index('report_id') for i in (1, 2))
    sets = M.groupby('paper', sort=True)
    ids = [p for p, _ in sets if p[:3] == 'goo'] + [p for p, _ in sets if p[:3] == 'ant']
    ys = {p: i + (p[:3] == 'ant') * .8 for i, p in enumerate(ids)}
    mark = {p: p + ('' if sets.get_group(p).strict_discipline.iloc[0] else ' *') for p in ids}
    fig, axs = plt.subplots(2, 4, figsize=(15, 11.5), sharey=True)
    for ax, k in zip(axs.flat, w.COLS):
        ax.axvline(0, color='#525252', lw=1)
        for p, y in ys.items():
            for o in sets.get_group(p).openai:
                ax.plot([A.loc[o, k], B.loc[o, k]], [y + .22] * 2, color=COL['oai'], lw=.8, alpha=.5)
                ax.plot(A.loc[o, k], y + .22, 'o', ms=4.5, mfc='white', mec=COL['oai'], mew=1)
                ax.plot(B.loc[o, k], y + .22, 'o', ms=4.5, color=COL['oai'])
            c_ = COL[p[:3]]
            ax.plot([A.loc[p, k], B.loc[p, k]], [y - .16] * 2, color=c_, lw=1.2, alpha=.6)
            ax.plot(A.loc[p, k], y - .16, 'D', ms=7, mfc='white', mec=c_, mew=1.5)
            ax.plot(B.loc[p, k], y - .16, 'D', ms=7, color=c_)
        ax.set_title(NAME[k], fontsize=11.5, loc='left')
        ax.grid(axis='x', color='#ececec')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right', 'left']].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axs[0, 0].set_yticks(list(ys.values()), [mark[p] for p in ids])
    axs[0, 0].invert_yaxis()
    L = axs[1, 3]
    L.axis('off')
    h = [plt.Line2D([], [], marker='D', ls='', ms=8, color=COL['goo'], label='Google report'),
         plt.Line2D([], [], marker='D', ls='', ms=8, color=COL['ant'], label='Anthropic report'),
         plt.Line2D([], [], marker='o', ls='', ms=6, color=COL['oai'], label='its two matched OpenAI reports'),
         plt.Line2D([], [], marker='o', ls='', ms=7, color='#525252', label='filled: stage 2, all from PDF'),
         plt.Line2D([], [], marker='o', ls='', ms=7, mfc='white', mec='#525252', label='open: stage 1, mixed formats')]
    L.legend(handles=h, loc='upper left', frameon=False, fontsize=11.5)
    L.text(.02, .42, 'Each mark is one report minus its own\nmatched human paper. Left of zero:\nthe report is lower.\n\n'
           '* OpenAI matches come from a\n  neighbouring discipline', transform=L.transAxes, fontsize=11, va='top')
    fig.tight_layout()
    fig.savefig(w.c.ROOT / 'trials/figures/wb_lab_01_pairs.png', dpi=150)


if __name__ == '__main__':
    figure(w.todo()[0])

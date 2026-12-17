#!/usr/bin/env python3
"""WB report figures: all C1 pairs, halves marked, locked names (user decision 2026-12-13).

What this draws: the report versions of wb_01-wb_05, with the 98 half-A pairs (used to choose the
  headline) and the 101 half-B pairs (used once to confirm it) told apart in every figure.
Why: half A alone would leave out the papers that confirmed the result. wb_01-wb_05 stay as the W4
  record (Amendment 1.10). Descriptive; nothing is tested here.

  wbr_01_telescope.png    the lead picture: one panel per half, paper means on the human field
  wbr_02_disciplines.png  the same plane per discipline (>= 5 pairs); hollow = A, filled = B
  wbr_03_spoken.png       ph -> spoken arrows, one row per half
  wbr_04_windows.png      window densities per axis (dashed = A, solid = B), and the Schema
                          Recurrence Map on the shuffle-adjusted z readings (wb_03 plotted raw ones)
  wbr_05_paths3d.png      one example pair per discipline
  wbr_06_recurrence.png   recurrence plots of the same pairs
Example pairs: the section 7 rule on z_S, applied to all pairs (results/wb_report_pairs.csv).

    ../.venv/bin/python wb_report_figures.py
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import wb_core as wb
import wb_figures as wf
import wb_screen as ws
from wb_figures import AI_C, AI_M, GRID, HU_C, HU_M, INK, MUTED, SURFACE, plt

LH = 'Word-Class Entropy, H (bits)'
LS = 'Local Combinatorial Entropy, S (bits)'
LM = 'Schema Recurrence, M'
HALF = {'A': 'Half A: used to choose the headline', 'B': 'Half B: used once to confirm it'}
FRENCH = 'hum-match-0151'
WORDING = 'AI-lab reports against pre-2023 human proofs.'


def save(fig, name, note, top=0.94, bottom=0.03, h_pad=None):
    fig.text(0.01, 0.006, note, fontsize=7, color=MUTED)
    fig.tight_layout(rect=(0, bottom, 1, top), h_pad=h_pad)
    fig.savefig(wf.FIG / name, dpi=150)
    plt.close(fig)


def title(fig, text):
    fig.suptitle(text, x=0.01, ha='left', fontsize=10.5, color=INK)


def points(ax, ids, M, j, color, mk, half, size=20):
    """Hollow = half A, filled = half B."""
    ax.scatter([M[x][0] for x in ids], [M[x][j] for x in ids], s=size, marker=mk,
               facecolors=color if half == 'B' else SURFACE,
               edgecolors=SURFACE if half == 'B' else color,
               linewidths=0.5 if half == 'B' else 0.9, zorder=4 if mk == AI_M else 3)


def limits(ref, lev, M):
    dens, o, st = ref.grid
    ii, jj = np.nonzero(dens >= lev[0])
    hx = (o[0] + st[0] * np.array([ii.min(), ii.max()])) * ref.sd[0]
    hy = (o[1] + st[1] * np.array([jj.min(), jj.max()])) * ref.sd[1]
    V = np.array(list(M.values()))
    return wf.robust_lims(np.r_[hx, np.percentile(V[:, 0], [1, 99])],
                          np.r_[hy, np.percentile(V[:, 1], [1, 99])], pad=0.04)


def off_note(ax, ids, M, out, j=1):
    off = [x for x in ids if out(M[x][0], M[x][j])]
    if off:
        ax.text(0.98, 0.02, 'off-panel: ' + ', '.join(
            x + (' (the French paper)' if x == FRENCH else '') for x in off),
            transform=ax.transAxes, ha='right', fontsize=6.5, color=MUTED)


def links(ax, g, M):
    for r in g.itertuples():
        a, h = M[r.ai], M[r.match]
        ax.plot([a[0], h[0]], [a[1], h[1]], color=GRID, lw=0.6, zorder=1)


def telescope(A, M, ref):
    lev = wf.hdr_levels(ref)
    xl, yl, out = limits(ref, lev, M)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharex=True, sharey=True)
    for ax, h in zip(axes, 'AB'):
        g = A[A.half == h]
        wf.style(ax)
        wf.contour_field(ax, ref, lev)
        links(ax, g, M)
        for ids, c, mk in ((g.match, HU_C, HU_M), (g.ai, AI_C, AI_M)):
            ax.scatter([M[x][0] for x in ids], [M[x][1] for x in ids], s=26, marker=mk, color=c,
                       edgecolors=SURFACE, linewidths=0.6, zorder=3 + (mk == AI_M))
        lower = np.mean([M[r.ai][1] < M[r.match][1] for r in g.itertuples()])
        ax.set_title(f'{HALF[h]}\n{len(g)} pairs; the AI report is lower on S in {lower:.0%}',
                     loc='left', fontsize=9, color=INK)
        off_note(ax, [*g.ai, *g.match], M, out)
        ax.set_xlabel(LH)
    axes[0].set(xlim=xl, ylim=yl, ylabel=LS)
    axes[0].legend(handles=[
        Line2D([], [], ls='', marker=AI_M, color=AI_C, label='AI-lab report'),
        Line2D([], [], ls='', marker=HU_M, color=HU_C, label='matched human paper'),
        Line2D([], [], color=MUTED, lw=1.3, label='human field: 50% of windows'),
        Line2D([], [], color=MUTED, lw=0.9, ls='dashed', label='80%'),
        Line2D([], [], color=MUTED, lw=0.6, ls='dotted', label='95%')],
        loc='upper left', fontsize=7.5, frameon=False)
    title(fig, 'The telescope: each paper\'s mean position on the two Form axes')
    save(fig, 'wbr_01_telescope.png', f'{WORDING} Windows of 81 tokens. The field is 274 half-A '
         'human papers, including the matched humans of half A; no half-B paper is in it.', 0.95)


def disciplines(A, M, ref, docs, ex):
    lev = wf.hdr_levels(ref)
    xl, yl, out = limits(ref, lev, M)
    discs = sorted(ex)
    cols, rows = 4, int(np.ceil((len(discs) + 1) / 4))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows), sharex=True, sharey=True)
    for i, ax in enumerate(axes.ravel()):
        if i == len(discs):
            ax.axis('off')
            ax.legend(handles=[Line2D([], [], ls='', marker=m, markeredgecolor=c,
                                      markerfacecolor=c if h == 'B' else SURFACE,
                                      label=f'{n}, half {h}')
                               for n, c, m in (('AI-lab report', AI_C, AI_M),
                                               ('matched human', HU_C, HU_M)) for h in 'AB'],
                      loc='center', fontsize=8, frameon=False)
            continue
        if i > len(discs):
            ax.axis('off')
            continue
        wf.style(ax)
        wf.contour_field(ax, ref, lev)
        g = A[A.discipline == discs[i]]
        links(ax, g, M)
        for h in 'AB':
            points(ax, g.match[g.half == h], M, 1, HU_C, HU_M, h)
            points(ax, g.ai[g.half == h], M, 1, AI_C, AI_M, h)
        off_note(ax, [*g.ai, *g.match], M, out)
        n = g.half.value_counts()
        ax.set_title(f'{discs[i]}\n{n.get("A", 0)} pairs in A, {n.get("B", 0)} in B', loc='left',
                     color=INK, fontsize=7.5)
        ax.set(xlim=xl, ylim=yl)
        ax.tick_params(labelbottom=True, labelleft=True)
        if i % cols == 0:
            ax.set_ylabel('S (bits)')
        ax.set_xlabel('H (bits)')
    title(fig, 'The telescope by discipline (H = Word-Class Entropy, S = Local Combinatorial '
               'Entropy)')
    save(fig, 'wbr_02_disciplines.png', f'{WORDING} Disciplines with at least 5 pairs. Grey: the '
         'human field (50 / 80 / 95% of windows).', 0.96)


def spoken(A, M):
    ids = [*A.ai, *A.match]
    sp = {r: wb.seg_means(ws.load_doc(r, 'spoken')) for r in ids}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.4), sharex=True, sharey='col')
    for c, (j, lab) in enumerate(((1, LS), (2, LM))):
        xl, yl, out = wf.robust_lims([v[0] for d in (M, sp) for v in (d[r] for r in ids)],
                                     [v[j] for d in (M, sp) for v in (d[r] for r in ids)])
        for r_, h in enumerate('AB'):
            ax, g = axes[r_, c], A[A.half == h]
            wf.style(ax)
            for grp, col, mk in ((g.match, HU_C, HU_M), (g.ai, AI_C, AI_M)):
                for r in grp:
                    ax.annotate('', xy=(sp[r][0], sp[r][j]), xytext=(M[r][0], M[r][j]),
                                arrowprops={'arrowstyle': '-|>', 'color': col, 'lw': 0.6,
                                            'alpha': 0.6, 'mutation_scale': 6})
                ax.scatter([M[r][0] for r in grp], [M[r][j] for r in grp], s=12, marker=mk,
                           color=col, edgecolors=SURFACE, linewidths=0.4, zorder=3)
            ax.set(xlim=xl, ylim=yl, ylabel=lab)
            off = [r for r in [*g.ai, *g.match] if out(M[r][0], M[r][j]) or out(sp[r][0], sp[r][j])]
            if off:
                ax.text(0.98, 0.02, f'partly off-panel: {len(off)}', ha='right', fontsize=6.5,
                        transform=ax.transAxes, color=MUTED)
            if c == 0:
                ax.set_title(f'Half {h}: {len(g)} pairs', loc='left', fontsize=9, color=INK)
            if r_ == 1:
                ax.set_xlabel(LH)
    axes[0, 1].legend(handles=[Line2D([], [], ls='', marker=AI_M, color=AI_C, label='AI-lab report'),
                               Line2D([], [], ls='', marker=HU_M, color=HU_C, label='matched human')],
                      loc='upper right', fontsize=7.5, frameon=False)
    title(fig, 'Math as language: where each paper moves when its formulas are read aloud '
               '(marker = as written, arrowhead = read aloud)')
    save(fig, 'wbr_03_spoken.png', WORDING, 0.96)


def windows(A, docs, field, D):
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.2), gridspec_kw={'width_ratios': [1, 1, 1, 1.25]})
    grp = lambda c, h: sorted(A[A.half == h][c])                              # noqa: E731
    rows = (('human field', [(field, 'solid')], MUTED),
            ('AI-lab report', [(grp('ai', 'A'), 'dashed'), (grp('ai', 'B'), 'solid')], AI_C),
            ('matched human', [(grp('match', 'A'), 'dashed'), (grp('match', 'B'), 'solid')], HU_C))
    for j, (ax, lab) in enumerate(zip(axes[:3], (LH, LS, LM))):
        wf.style(ax)
        pool = {(k, ls): np.concatenate([wb.field_windows(docs[r])[:, j] for r in ids])
                for k, (_, sets, _) in enumerate(rows) for ids, ls in sets}
        allv = np.concatenate(list(pool.values()))
        grid = np.linspace(*np.nanpercentile(allv, [0.5, 99.8]), 400)
        for k, (name, sets, col) in enumerate(rows):
            off = (2 - k) * 0.65
            for _, ls in sets:
                x = pool[k, ls]
                gx, y = wf.kde_line(x, grid, wf.sj_bandwidth(x))
                y = off + y / y.max() * 0.52
                if ls == 'solid':
                    ax.fill_between(gx, off, y, color=col, alpha=0.2, lw=0)
                ax.plot(gx, y, color=col, lw=1.2, ls=ls)
            if j == 0:
                ax.text(grid[0], off + 0.07, name, fontsize=7.5, color=INK)
        ax.set_yticks([])
        ax.set_xlabel(lab)
    axes[0].legend(handles=[Line2D([], [], color=INK, ls='dashed', label='half A'),
                            Line2D([], [], color=INK, label='half B')], loc='upper left',
                   fontsize=7, frameon=False)
    ax = axes[3]
    wf.style(ax)
    X = D[['occupancy_mean_z', 'burst_share_z']].astype(float)
    ids = [*A.ai, *A.match]
    xl, yl, out = wf.robust_lims(X.loc[ids].iloc[:, 0], X.loc[ids].iloc[:, 1])
    M2 = {r: X.loc[r].to_numpy() for r in ids}
    for h in 'AB':
        points(ax, grp('match', h), M2, 1, HU_C, HU_M, h, 16)
        points(ax, grp('ai', h), M2, 1, AI_C, AI_M, h, 18)
    for v in (ax.axhline, ax.axvline):
        v(0, color=MUTED, lw=0.9)
    n_off = sum(out(*M2[r]) for r in ids)
    if n_off:
        ax.text(0.98, 0.02, f'{n_off} off-panel', transform=ax.transAxes, ha='right', fontsize=6.5,
                color=MUTED)
    ax.set(xlim=xl, ylim=yl, xlabel='Recurrence Coverage (z)', ylabel='Recurrence Clustering (z)')
    ax.set_title('Schema Recurrence Map (hollow = A, filled = B)\n0 = the same document with its '
                 'sentences shuffled', loc='left', fontsize=8, color=INK)
    title(fig, 'The windows behind the means, and how repeats are spread')
    save(fig, 'wbr_04_windows.png', f'{WORDING} Curves are scaled to equal height. The human field is half-A papers only.', 0.95)


def paths(A, docs, ex):
    info = A.set_index('ai')
    discs = sorted(ex)
    rows = int(np.ceil(len(discs) / 4))
    fig = plt.figure(figsize=(14.4, 4.2 * rows))
    for i, d in enumerate(discs):
        ax = fig.add_subplot(rows, 4, i + 1, projection='3d')
        for rid, col in ((ex[d], AI_C), (info.match[ex[d]], HU_C)):
            doc = docs[rid]
            Y, sg = doc['X'][doc['stride']], doc['seg'][doc['stride']]
            for s in np.unique(sg):
                ax.plot(*Y[sg == s].T, color=col, lw=0.8, alpha=0.85)
        ax.set_title(f'{d}\n{ex[d]} and {info.match[ex[d]]}, half {info.half[ex[d]]}', fontsize=7,
                     color=INK, loc='left')
        ax.set_xlabel('H', fontsize=7)
        ax.set_ylabel('S', fontsize=7)
        ax.set_zlabel('M', fontsize=7)
        ax.tick_params(labelsize=6)
    title(fig, 'A paper\'s path through (H, S, M): one example pair per discipline '
               '(orange = AI-lab report, blue = matched human)')
    save(fig, 'wbr_05_paths3d.png', f'{WORDING} H = Word-Class Entropy, S = Local Combinatorial '
         'Entropy, M = Schema Recurrence. Pairs chosen by rule: nearest the discipline\'s median '
         'difference on z_S.', 0.96, h_pad=4)


def recurrence(A, docs, ref, ex):
    info = A.set_index('ai')
    discs = sorted(ex)
    cols = int(np.ceil(len(discs) / 2))
    fig, axes = plt.subplots(4, cols, figsize=(2.5 * cols, 11.4))
    for ax in axes.ravel():
        ax.axis('off')
    for i, d in enumerate(discs):
        for k, (rid, col) in enumerate(((ex[d], AI_C), (info.match[ex[d]], HU_C))):
            ax = axes[2 * (i // cols) + k, i % cols]
            ax.axis('on')
            doc = docs[rid]
            st = doc['stride']
            Y = wb._finite(doc['X'][st[doc['seg'][st] == doc['seg'][st][0]]] / ref.sd)
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_color(GRID)
            if len(Y) >= wb.K8_MIN_POINTS:
                Q = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1))
                R = Q <= np.quantile(Q[np.triu_indices(len(Y), 1)], wb.K8_RR)
                ax.imshow(R, cmap=wf.matplotlib.colors.ListedColormap([SURFACE, col]),
                          origin='lower', interpolation='nearest')
            else:
                ax.text(0.5, 0.5, 'too short', ha='center', transform=ax.transAxes, color=MUTED)
            ax.set_title((f'{d}\n' if k == 0 else '') + f'{rid}, half {info.half[ex[d]]}',
                         fontsize=6.5, color=INK, loc='left')
    title(fig, 'When a paper returns to an earlier state (first segment; orange = AI-lab report, '
               'blue = its matched human below)')
    save(fig, 'wbr_06_recurrence.png', f'{WORDING} Each plot marks the closest 10% of window pairs '
         'in (H, S, M).', 0.96, h_pad=2.5)


def main():
    P, _ = ws.tables()
    S = pd.read_csv(ws.RES / 'wb_split.csv', keep_default_na=False)
    A = S[S.c1].reset_index(drop=True)
    assert A.half.value_counts().to_dict() == {'A': 98, 'B': 101}
    F = pd.read_csv(ws.RES / 'wb_field.csv')
    field = sorted(F[F.in_field].human)
    T = pd.concat([pd.read_csv(ws.RES / f) for f in ('wb_scores.csv', 'wb_confirm_scores.csv')])
    ex = wf.example_pairs(A, T, 'b0_zS')
    info = A.set_index('ai')
    pd.DataFrame([{'discipline': k, 'ai': v, 'match': info.match[v], 'half': info.half[v]}
                  for k, v in sorted(ex.items())]).to_csv(ws.RES / 'wb_report_pairs.csv', index=False)
    docs = {r: ws.load_doc(r, 'ph') for r in sorted({*A.ai, *A.match, *field})}
    ref = wb.Ref([docs[f] for f in field])
    M = {r: wb.seg_means(docs[r]) for r in {*A.ai, *A.match}}
    for h in 'AB':
        g, D = A[A.half == h], P['ph']
        for k in ('occupancy_mean', 'occupancy_mean_z', 'burst_share', 'burst_share_z'):
            a, b = D.loc[g.ai, k].to_numpy(float), D.loc[g.match, k].to_numpy(float)
            print(f'half {h} {k:17s} AI {np.nanmedian(a):.3f}  human {np.nanmedian(b):.3f}  '
                  f'AI higher in {np.mean(a > b):.0%}')
    telescope(A, M, ref)
    disciplines(A, M, ref, docs, ex)
    spoken(A, M)
    windows(A, docs, field, P['ph'])
    paths(A, docs, ex)
    recurrence(A, docs, ref, ex)
    print(f'6 figures, {len(ex)} disciplines, peak {ws.peak_mb():.0f} MB')


if __name__ == '__main__':
    main()

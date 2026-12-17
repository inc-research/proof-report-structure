#!/usr/bin/env python3
"""The papers studied, one row each: the supplementary list for the academic report.

Ids, titles, dates and links only, never text. Built from prove/catalog.csv, prove/catalog_human.csv,
results/wb_split.csv, results/wb_field.csv and results/prf_documents.csv.

    python trials/wb_paper_list.py      # -> trials/results/wb_paper_list.csv
"""
import pandas as pd

import prf_common as c

rd = lambda p: pd.read_csv(p, dtype=str, keep_default_na=False)                # noqa: E731

# not in the catalogue: printed in ant-001; ant-002 prints no date but cites 2026 work
DATES = {'ant-001': '2026-10-26', 'ant-002': '2026'}


def main():
    a, h = rd(c.ROOT / 'prove' / 'catalog.csv'), rd(c.ROOT / 'prove' / 'catalog_human.csv')
    d = pd.read_csv(c.RES / 'prf_documents.csv')
    d = d[(d.variant == 'ph') & (d.genre == 'paper') & ~d.doc_id.str.contains('@')]
    route = dict(zip(d.report_id, d.route))
    sp = pd.read_csv(c.RES / 'wb_split.csv')
    half = dict(zip(sp.ai, sp.half))
    field = set(pd.read_csv(c.RES / 'wb_field.csv').query('in_field').iloc[:, 0])
    rows = []
    for r in a[a.report_id.isin(route)].itertuples():
        rows.append((r.report_id, 'AI-lab report', r.lab, r.title, r.date or DATES[r.report_id], r.discipline, '', half.get(r.report_id, ''),
                     '', route[r.report_id], r.license, r.url_report, f'{r.repo} {r.repo_sha}'))
    for r in h.itertuples():
        role, pair = ('matched human paper', r.matched_to) if r.kind == 'human_matched' else ('cited predecessor', r.predecessor_of)
        hs = sorted({half[x] for x in pair.split('|') if x in half})
        rows.append((r.report_id, role, '', r.title, r.published, r.discipline or r.primary_category, pair, '|'.join(hs),
                     'yes' if r.report_id in field else '', route.get(r.report_id, 'not analysed'), r.license, r.url_report, r.arxiv_id))
    L = pd.DataFrame(rows, columns=['id', 'role', 'lab', 'title', 'date', 'field_or_category', 'paired_with', 'half', 'in_human_field',
                                    'read_from', 'licence', 'url', 'source_id'])
    assert L.id.is_unique and (L.title != '').all() and set(route) <= set(L.id)
    used = L[L.read_from != 'not analysed']
    assert used.role.value_counts().to_dict() == {'cited predecessor': 365, 'AI-lab report': 200, 'matched human paper': 199}
    assert used[used.role == 'AI-lab report'].date.str.startswith('2026').all()
    L.to_csv(c.RES / 'wb_paper_list.csv', index=False)
    print(len(L), used.groupby('role').date.agg(['count', 'min', 'max']).to_string(), (L.in_human_field == 'yes').sum(), sep='\n')


if __name__ == '__main__':
    main()

# The informational structure of AI-lab proof reports, compared with human proof papers

Code, readings and result tables for the paper by Ian Carleton (software@inc-research.com,
ORCID [0009-0000-5071-0367](https://orcid.org/0009-0000-5071-0367)).
**Read the paper:** [`paper.pdf`](paper.pdf) (also as [`paper.html`](paper.html): download it and open it in a browser).
**Archived on Zenodo (all versions):** [doi.org/10.5281/zenodo.25362793](https://doi.org/10.5281/zenodo.25362793). Version 1.0.0 prints the DOI
10.5281/zenodo.25338562, which was reserved during a Zenodo outage and never registered: use the DOI above.

![Each paper's mean position on H and S](trials/figures/wbr_01_telescope.png)

*Each paper's mean position on Word-Class Entropy (H) and Local Combinatorial Entropy (S). Triangles are AI-lab reports,
circles are their matched human papers. Left: the half used to choose the score. Right: the half used once to confirm it.*

We compared 200 proof reports published by AI laboratories in 2026 (below, AI-lab reports) with human papers from before
2023: one matched on field and length (199 pairs), and the papers each AI-lab report cites (177 pairs). The AI-lab reports
are lower on all three axes of the core vector.

| axis | what it reads | d, matched pairs | AI-lab report lower in |
|---|---|---:|---:|
| H, Word-Class Entropy | the mix of word classes in a passage | −0.85 | 92% of pairs |
| S, Local Combinatorial Entropy | how varied the pairings of neighbouring classes are | −2.76 | 97% |
| M, Schema Recurrence | the share of schema uses that repeat one already in the passage | −1.09 | 82% |

**Read these limits with the result.** Era and authorship cannot be separated here. 93% of the AI-lab reports come from
one laboratory. The study measures structure. It does not measure correctness or quality, and it is not a detector.
H depends on fine distinctions between word classes: when the classes most easily confused are merged, the gap on H
closes while the gap on S stays large (paper, Section 6 and Table A6).

## What is here

| | |
|---|---|
| `paper.html` | the paper, in one file |
| `trials/results/wb_paper_list.csv` | every paper studied: title, date, source, licence and pair |
| `trials/results/` | the readings of every paper and segment, and every table the paper is built from |
| `trials/*_prestated.md`, `trials/wb_tagger_plan.md` | the plans, fixed before each stage was computed, with dated amendments |
| `trials/` | the analysis code |
| `takeX/` | the modules that compute H, S, M and the Schema Recurrence Map |

- **The folder names are those of the working project,** so that paths in the plans still point to the right files.
- **Names in the code:** `prf` is the first comparison (17 readings), `wb` the second stage (choosing and confirming a
  score) and the paper. "The user" in the plans is the author. Documents the plans mention and this repository lacks are
  working notes.
- **The plans are published as frozen,** except that two of them (`prf_prestated.md`, `wb_prestated.md`) named the
  path of a private working note. Only that path is removed.
- **Some modules are cut down** to the functions this study uses. Their first lines say so.

## Build the paper from the stored tables

Python 3.11. This needs none of the papers.

    python -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python trials/wb_academic_report.py      # writes paper.html

These also run from the stored tables:

    python trials/prf_contrasts.py           # the planned tests on 17 readings
    python trials/wb_m_check.py              # the checks on M
    python trials/wb_disclosure_check.py     # without Anthropic's four reports

## Repeat the whole study

**The text of the papers is not redistributed.** The scripts fetch it from the original sources. Checksums are in
`prove/corpus_proofs/`. Run the steps in this order.

| step | commands (`python trials/…`) |
|---|---|
| 1. Fetch | `prf_fetch.py`, then `prf_fetch.py --catalog human` |
| 2. Convert to text | `prf_build.py --all --tag stage1`, then `prf_build.py --all --catalog human --tag human1`, then `prf_build.py --ids goo-010 --route pdf --tag pilot-check` |
| 3. Tag, cut into segments | `prf_tag.py --tags stage1 human1 pilot-check`, `prf_segment.py` |
| 4. Read | `prf_readings.py run`, `prf_readings.py collect` |
| 5. Test | `prf_contrasts.py`, `prf_c5_check.py`, `prf_explore.py` |
| 6. Window values | `wb_windows.py run`, `wb_windows.py check` |
| 7. Choose and confirm a score | `wb_fixtures.py`, `wb_screen.py`, `wb_confirm.py`, `wb_trim.py`, `wb_sensitivity.py` |
| 8. Pilot across laboratories | `wb_lab_match.py`, then `wb_lab_pilot.py` with `stage1`, `build`, `check`, `read`, `map`, `stage2` |
| 9. Later checks | `wb_paper_list.py`, `wb_coverage_check.py`, `wb_shape.py`, `wb_m_check.py`, `wb_type_count.py`, `wb_disclosure_check.py`, `wb_tagger_power.py`, `wb_tagger_merge.py` |
| 10. Figures, paper | `wb_lab_figures.py`, `wb_report_figures.py`, `wb_map_example.py`, `wb_academic_report.py` |

- `prf_catalog.py` and `prf_catalog_human.py` made the two catalogues. Do not rerun them to repeat this study: the
  listings they query have changed since.
- `wb_confirm.py` refuses to run while `wb_confirm.csv` exists, because the confirming half was to be scored once.
- **The tagger check** was made with `wb_tagger_sample.py` and `wb_tagger_score.py`. The sample holds sentences from the
  papers, so only its results are here. `wb_tagger_cases.csv` lists every
  disagreement, word by word, with the later reading of each.
- Three columns in the tables (`human_involvement`, `provenance_note`, `region_labels`) quoted the papers or their
  repositories. They are blanked or replaced by markers. The classes used in the analysis are in
  `human_involvement_coded`.
  One quoted note in `prove/catalog.csv` is shortened for the same reason.

## Licences and sources

- **Paper and figures:** CC BY 4.0 (`LICENSE-paper.txt`). **Code and result tables:** MIT (`LICENSE`).
- **The papers studied keep their own licences,** listed in `wb_paper_list.csv` for the AI-lab
  reports, and on each paper's arXiv page for the human ones. The AI-lab reports come from
  [`openai/math`](https://github.com/openai/math),
  [`google-research/google-research`](https://github.com/google-research/google-research),
  [`anthropics/formal-math`](https://github.com/anthropics/formal-math) and [hexagonmath.org](https://hexagonmath.org).
  The human papers come from [arXiv](https://arxiv.org).

This study was carried out with Claude, a model made by Anthropic. The paper's Disclosure says what it did and what the
author did.

To cite this work, see `CITATION.cff`, or cite: Carleton, I. (2026). *The informational structure of AI-lab proof reports,
compared with human proof papers* (version 1.0.1). Zenodo. https://doi.org/10.5281/zenodo.25362793

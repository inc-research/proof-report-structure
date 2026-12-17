# WB: pre-stated headline-measure selection (FROZEN on 2026-12-11)

Board: `WHITEBOARD.md` §6–§7, accepted by the user as they stand on 2026-12-08, together with the
reference-field rule, the S7 threshold (ρ ≥ 0.7) and the C2 bar (same sign, |d| ≥ 0.3).
Literature: `trials/WB_LITERATURE.md`.
Plan: [private working note, path removed in the public copy].

**Status: FROZEN on 2026-12-11.** All three conditions hold:
1. the user signs §12 (the operationalisations this draft had to fix beyond the board): **done,
   2026-12-08**;
2. `wb_fixtures.py` passes in full (§9): **done, 2026-12-09**. F1 and F3–F10 pass. F2 (B0 power 0.64,
   short of 0.8) is reported as a statement of power, by the user's decision of 2026-12-09 (see §9);
3. the window-series reproduction check passes (§2.3): **done, 2026-12-11**. The full W3 run built
   2,313 documents; 4,248 segments were checked with 0 window-count mismatches and max |diff|
   8.9e-16 (H), 2.2e-16 (S), 9.7e-17 (M) against the 1e-9 gate (`results/wb_windows_check.csv`).

The freeze is its own commit, which sets this line to FROZEN. After that nothing is tuned, and any
change is a dated amendment appended at the end. **No screening reading has been computed.**
The only real-data computation before the freeze is the §2.3 reproduction of PRF values that are
already published.

---

## 1. Question

Which representation of the core vector (H, S, M) gives the most informative **per-document**
headline? A good headline places one proof report against the field of human proof papers, and
carries the AI–human difference that PRF found.

The per-axis delta (B0) is the baseline to beat. There may be one winner per half:
- the entropy set (H, S);
- the schema axis M.

MM is not selected; it is reported as M's supporting map. No measure joins the vector in this
round. A strong non-axis measure can only be flagged.

## 2. Units and data

### 2.1 Corpus and pairs

- **The corpus is PRF's** (`prf_prestated.md` §2, frozen):
  - 200 AI papers on the primary route;
  - the human matched and predecessor papers;
  - the same 1,500-token exclusion and the same segments: up to 4 × 5,000 `ph` tokens, front,
    middle and back, with the same cuts in `prose` and `spoken`.
- **Pairs.** C1 has **199** pairs (AI paper against its matched human). C2 has **177** (AI paper
  against the mean over its predecessors). Both come from `prf_contrasts.pair_table`.
- **Out of scope:**
  - C3 (labs). It goes to an internal document after W5.
  - C4 (single cases).
  - The `repo_doc` stratum.

### 2.2 Window series (W3, `trials/wb_windows.py`)

- **Windows:** r = 40 token windows (81 tokens), full windows only, computed **within each PRF
  segment**. No window crosses a segment cut.
- **Per window:** H (POS entropy), S (spectral entropy of POS co-occurrence) and M (return mass).
  These are exactly the core definitions (`METRIC_LIBRARY.md` §2), produced by reusing
  `prf_readings.doc_arrays`, `segment_view` and `level_layer`. The frozen core is read-only.
- **Variants:** `ph` (primary), `prose` (sign check) and `spoken` (the C5 picture only).
- **Scale:** r = 40 only. r = 20 or 80 runs only if a reason arises, and is reported as a zoom or
  sensitivity result, never as a criterion.
- **Output:** `trials/cache/wb_windows/<doc_id>.npz`, float64, with the segment index and the
  window-centre token for each window.
- **Source of the values:** the window matrix X returned by `seam_series.token_series(v, 'pos', 40,
  True)`, the same matrix whose `nanmean` gives PRF's levels (`prf_common.summary`).
- **Empty windows:** M is NaN in a window with no schema events. Such windows are kept as NaN; M
  scores skip them, and H and S scores use them.
- **Stride points:** every 81st window of a segment, starting at its first. These approximately
  independent states are used where §4 says "stride".

### 2.3 Reproduction check (a freeze condition)

For every `ph` segment, the mean of its window series must reproduce PRF's
`level_H/level_S/level_M` in `prf_segments.csv` to within **1e-9**. A failure blocks the freeze.

### 2.4 The split

- **Seed:** `20261208`. Output: `trials/results/wb_split.csv`.
- **Unit:** each of the 199 C1 AI papers is assigned to half **A** or half **B**, stratified by
  discipline:
  - within each discipline, the papers are shuffled and alternately assigned;
  - the odd paper of each discipline goes to A or B by a seeded coin, so the halves differ by at
    most a few pairs.
- **Followers:** each AI paper's matched human and its C2 pair follow it into the same half.
- **Never split:** oai-0151 (C1 match below the floor) and the 21 AI papers without a predecessor
  follow the same rule. Each is placed in a half and simply lacks that pair.

### 2.5 The human reference field

- **Members:** the field ℱ is the set of human papers **linked only to half-A AI papers**, either
  as a match or as a predecessor.
  - 35 human papers are linked to two or more AI papers. A shared paper whose links include any
    half-B paper is **left out of ℱ**. It still takes part in its own pairs.
  - ℱ is fixed when the split is made, then frozen.
- **Leave own pair out.** When a document of AI paper X's pairs is scored, ℱ drops X's matched
  human and X's predecessors. This applies to X, its match and its predecessors alike.
  - Half-B documents are scored against the frozen half-A field. No B document is in ℱ, so
    nothing needs to be dropped.
- **Weighting.** Each field paper has equal weight.
  - Where a candidate pools windows (K1, K3 and K5), each field paper contributes **its first 400
    stride-spaced windows**, or all of them if it has fewer. These are taken evenly across its
    segments.
  - Document-level field statistics (B0 and K4) use one mean per paper.

## 3. Statistics shared by every candidate

- **The per-document score.** Each candidate defines a score s(doc), computed from that document's
  windows and ℱ.
- **The paired statistic.** Exactly PRF's: the median over pairs of s(AI) − s(human), divided by
  the pooled within-group SD (`prf_contrasts._stat`).
  - In C2, s(human) is the mean over the predecessors.
- **The null.** 5,000 random AI/human label swaps within pairs (`prf_contrasts.paired_test`).
  Westfall–Young max-T is taken over the screened battery (§5). Seeds follow
  `prf_contrasts.seed` with a new contrast id per half.
- **Paired probability of superiority (PoS).** The share of pairs in which the AI paper's score
  lies on the side of the median difference. Ties count ½.
- **Bootstrap CI.** 2,000 resamples of pairs, percentile 95%, seeded.
- **SESOI:** |d| = 0.3.

## 4. The candidates (per-document scores)

**Notation.** Axes are a ∈ {H, S, M}. z-units mean that the field's document-mean SD on that axis
has been divided out. The cell count, bandwidths and fixed constants below are part of this
pre-statement.

| id | per-document score s(doc) | half | role |
|---|---|---|---|
| **B0** | z_a = (doc mean_a − field mean_a) / field SD_a, for a = H, S, M; plus **Δ_HS = (\|z_H\| + \|z_S\|)/2** (Burrows-type) | each axis; (H, S) | prespecified baseline |
| **K4** | the percentile of the doc's mean_a within ℱ's paper means (mid-rank), for a = H, S, M | each axis | prespecified companion |
| **K1** | the **Wasserstein-1** distance, in z-units, between the doc's window values on axis a and ℱ's pooled window values; a = H, S, M | each axis | screened |
| **K3** | the **energy distance** between the doc's stride windows and ℱ's pooled windows, in z-units: once in (H, S) and once on M | (H, S); M | screened |
| **K5** | the share of the doc's (H, S) windows lying **outside ℱ's 80% highest-density region**: a 2-D Gaussian KDE of ℱ with a Scott-rule bandwidth, the HDR level found by Hyndman's density-quantile method | (H, S) | screened, and the picture |
| **K6** | the **Fisher–Rao spread slope** of the doc's stride POS distributions: the GEO `spread_slope` at lags 1–3 strides, raw, with windows thinned to 75 symbols (`geo_dilution`) | H substrate | screened |
| **K7** | the **entropy rate** of a first-order chain on stride steps: cells are ℱ's tertiles per axis (9 cells for (H, S), 3 for M); transition counts with KT add-½ (B-EST); h = −Σ π_i P_ij log₂ P_ij, using the empirical π. Computed per segment, then averaged per doc | (H, S); M | screened |
| **K8** | the **RQA determinism** (DET, minimum line 2) of the doc's stride path in z-units (H, S, M). The threshold is set per segment to give a **recurrence rate of 10%**. Computed per segment (when ≥ 10 stride points), then averaged per doc | all | screened |

**Notes.**
- **K6 runs without its P1 null.** S5 forbids new null draws. GEO's separating reading was the
  P1 z, so the raw slope may be weaker or confounded. This choice is flagged for the user in §12.
- **K1, K3 and K5 belong to one family** (R-L3). If several of them pass, they count as one
  piece of evidence.
- The screened battery has **10 scores**: K1 ×3, K3 ×2, K5, K6, K7 ×2 and K8.

## 5. Order of operations

1. **Fixtures** (§9) and the **reproduction check** (§2.3), then the **freeze**.
2. **The split** (§2.4) and the **field** (§2.5).
3. **Screening on half A.** Compute all 12 B0/K4 scores and the 10 screened scores. Apply S1–S7
   (§6).
   - At most **one winner per half**: the passing candidate with the largest |d| in C1.
   - Within the K1/K3/K5 family, only its best member can win.
   - If no screened candidate passes, **B0 (with K4) is the headline**, on parsimony.
4. **Confirmation on half B.** Run once, only on the winners (or on B0/K4 if none passed).
   - The test is **one-sided**, in the direction screened. Westfall–Young is taken over the
     winners only.
   - **Pass:** p_wy < 0.05, paired PoS ≥ 0.70, and the C2 bar on half B's C2 pairs.
   - A failure is reported as a failure, and the headline then falls back to B0.
   - B0 and K4 are reported on half B and on all pairs in every case.
5. **Report** (`trials/WB_RESULTS.md`), then **trimming** (§8) and the **naming lock**.

## 6. Standards (screening, on half A)

A screened candidate passes only if every standard holds.

- **S1 Discrimination:** C1 p_wy < 0.05 over the 10 screened scores, **and** paired PoS ≥ 0.70.
- **S2 Beats the baseline.** Either (a) or (b):
  - (a) its |d| in C1 is at least **0.3 greater** than the comparator's on half A. The comparator
    for (H, S) candidates is the largest |d| of B0's z_H, z_S and Δ_HS; for M candidates it is
    B0's z_M;
  - (b) it detects the planted **spread-only** difference with power ≥ 0.8 in fixture F4, where
    B0's power there is ≤ 0.2, **and** on half A its paired differences correlate with the
    comparator's at |ρ| < 0.8, so it carries information B0 does not.
- **S3 Robustness.** The same sign holds in all of the following:
  - **C2, with |d| ≥ 0.3** (mandatory, Q2);
  - `prose`;
  - no PDF-route papers, with p_perm < 0.05;
  - after residualising s on math density and punctuation (PRF's pooled OLS);
  - and |d| exceeds the **human topic floor** of the score, computed as in PRF
    (`prf_contrasts.topic_floor`) over the ℱ papers.
- **S4 Stability:**
  - the bootstrap 95% CI of d excludes 0;
  - over 200 random halvings of half A's pairs, the sign of d agrees in ≥ 95% of halvings;
  - the battery's |d| ranking agrees between the two halves with median Spearman ρ ≥ 0.8. This
    last check is battery-level and reported; see §12 item 4.
- **S5 Cost:** computed from the cached window series, with no null draws inside a reading, inside
  the 1.2 GB guard. All candidates in §4 are designed to meet this; a breach is a fail.
- **S6 Legibility:** the user's judgement, recorded on the board. Its result can be stated in one
  plain sentence per half for all three industry readers (Q7).
- **S7 Per-document reliability (Q1):**
  - (a) across half-A documents, both AI and human, the score computed on each document's first
    half of windows and on its second half agree with **Spearman ρ ≥ 0.7**. For a single-segment
    document, the halves are the halves of its windows;
  - (b) after residualising s on log document length, within each group, the C1 result keeps its
    sign with p_perm < 0.05.

## 7. The pictures (reported; never criteria)

- **The telescope image:** ℱ's 50/80/95% HDR contours on the (H, S) plane.
  - Overlaid on it, the AI and human paper footprints: each paper's mean position, plus its own
    80% HDR for chosen examples.
  - Per discipline, and pooled.
- **C5 (Q3):** on the same plane, one arrow per paper, from its `ph` mean position to its `spoken`
  mean position, coloured AI or human. A second panel shows M against H with the same arrows.
- **The M side:** per-axis ridgelines (window KDEs, with the Sheather–Jones bandwidth) of ℱ, AI and
  human. The MM supporting map is shown beside them (occupancy and burst share, from PRF).
- **The 3-D (H, S, M) path** (R4): one C1 pair per discipline with at least 5 pairs, chosen as
  the pair nearest the discipline's median d on the winning score. The choice is made by rule, not
  by eye.
- **Recurrence plots:** the same chosen pairs (K8).

## 8. Trimming (decided after W4; applied at W5)

- **Target:** about 4–5 kept readings, revisable on descriptive power, with the user's review.
- **Data:** half-A document means of the 17 PRF descriptors.
  - Within a signal family, a reading with |Spearman ρ| ≥ 0.8 against a stronger member (larger
    PRF C1 |d|) is a **merge candidate**.
  - A reading whose 90% CI for d lies inside ±0.3 (TOST at the SESOI) is **retired with
    evidence**.
- Retired readings stay documented in `METRIC_LIBRARY.md`.

## 9. Fixtures (`trials/wb_fixtures.py` → `trials/wb_fixtures.md`): all must pass

They run on synthetic window series. In the generative model:
- each paper's windows are an AR(1) series per axis, with φ = 0.9 at the window step;
- paper means are drawn per group;
- the pairs and field are built exactly as in §2.4–2.5.

| id | gate | pass |
|---|---|---|
| F1 | **null:** both groups from one generator; 200 batteries of 100 pairs | the max-T family-wise rejection rate ≤ 0.075 |
| F2 | **planted location shift**, d = 0.5 on one axis | **a statement of power, not a gate** (user, 2026-12-09). It was drafted as B0 power ≥ 0.8; the run of 2026-12-09 observed 0.64 (K4 0.67). PRF's claimed effects are d = 0.85–2.76 |
| F3 | **planted shape difference**: equal mean and SD, bimodal against unimodal windows | power is reported per candidate. This is the case where only window-level candidates can see anything |
| F4 | **planted spread-only difference**: equal means, AI between-window SD × 0.8 | power is reported per candidate; it is used by S2(b) |
| F5 | **leave own pair out:** a planted AI paper identical to its matched human | its pair difference is 0 for every score, and no paired document is in its field |
| F6 | **split:** determinism and balance | same seed, identical split; per discipline \|A − B\| ≤ 1 |
| F7 | **K7:** a planted 3-state chain with a known entropy rate | estimate within 0.05 bits at 200 steps |
| F8 | **K8:** the fixed recurrence rate | achieved RR within 10% ± 0.5% |
| F9 | **determinism** | two runs, byte-identical scores |
| F10 | **the core is untouched** | `core_snapshot.py --check`: 201 files intact before and after |

## 10. Budget

- **W3 (windows)** is the only heavy step. It is measured on 20 documents across the size range
  before the full run, and the **user's go** is required.
  - The run uses the PRF runner pattern: memory guard 1.2 GB, a deadline, a 20-min stall check and
    a `forkserver` pool, with nothing else running alongside.
  - Disk: about 6.7 M `ph` windows. Three variants at three float64 axes plus indices is about
    0.6 GB in total, which is to be confirmed.
- **Screening and confirmation:** the scores are computed once per document, and the 5,000 swaps
  act only on the scores. This is expected to take minutes.

## 11. Outputs

- `trials/results/wb_split.csv` and `wb_field.csv`;
- `trials/results/wb_scores.csv` (per document) and `wb_screen.csv` (the standards);
- `wb_confirm.csv`;
- `trials/WB_RESULTS.md`;
- figures `trials/figures/wb_*.png`;
- test cards on the board.

## 12. Choices this draft had to fix (beyond the board): SIGNED by the user as written, 2026-12-08

1. **Window series within PRF segments** (§2.2). This keeps the series identical to the PRF
   readings and makes the reproduction check exact.
2. **Field details** (§2.5):
   - shared human papers linked to any half-B paper are left out of ℱ;
   - 400 stride windows per field paper.
3. **The pair statistic, null and seeds are PRF's** (§3).
4. **S4 wording.** "Split-half rank agreement ≥ 0.8" is read as follows:
   - **per candidate:** sign agreement ≥ 95% over 200 halvings;
   - **battery-level:** median Spearman ρ ≥ 0.8 of the |d| ranking, which is reported. If the
     battery-level check fails, screening is still reported, but every pass is marked "unstable
     order".
5. **S2(b):** the power thresholds 0.8 and 0.2, and the information-overlap bar |ρ| < 0.8.
6. **K6 without its P1 null** (S5). The alternative is to allow K6 its P1 draws: a costed exception
   to S5, estimated at W3.
7. **The K7 cells** (tertiles) **and the K8 settings** (RR 10%, minimum line 2, ≥ 10 stride points).
8. **One winner per half;** the K1/K3/K5 family counts once.
9. **The fallback:** with no screened pass, or a failed confirmation, B0 with K4 is the headline.
10. **The pictures' example-pair rule** (§7).

## 13. Implementation notes (added before the freeze, 2026-12-08; ACCEPTED by the user, 2026-12-08)

These settle details that §2–§9 left open. None changes a standard. They are implemented in
`trials/wb_core.py` (field, scores, statistics) and `trials/wb_fixtures.py`.

- **Field pool (§2.5).** "The first 400 stride-spaced windows, taken evenly across its segments"
  is implemented as 400 stride windows **evenly spaced over all** of a paper's stride windows, so
  every segment contributes.
- **K3.** The cross term E|x − y| uses the whole pool. The within-field term E|y − y′| is constant
  for a given field and uses a fixed, seeded subsample of 4,000 pool points.
- **K5.** A binned 2-D KDE on a 256 × 256 grid:
  - the histogram is smoothed with a Gaussian filter at the Scott bandwidth, h_j = sd_j · n^(−1/6);
  - densities at points are read off by bilinear interpolation, and points outside the grid have
    density 0;
  - λ₈₀ is the 20% quantile of the pool's own densities (Hyndman).

  K5 is scored on all of the document's windows. K3, K7 and K8 use its stride windows.
- **K6.** The 75-symbol thinning is seeded from a CRC32 of the document's stride counts, so two
  documents with identical content get identical scores (fixture F5).
- **K7.** A state missing because M is NaN breaks the chain: transitions touching it are skipped.
- **K8.** The threshold is the 10% quantile of the off-diagonal distances of the segment's stride
  path. DET is the share of off-diagonal recurrence points on diagonal lines of length ≥ 2.
- **K8's half.** It reads all three axes, so it competes in both halves, against the larger
  comparator (the largest |d| of all four B0 scores) in S2(a).
- **Fixture details:**
  - **F1–F4:** 2,000 swaps (the real run uses 5,000); 100 pairs; a separate 60-paper field. Power
    in F2–F4 is the rejection rate at p_wy < 0.05 within each score's family (B0 4, K4 3,
    screened 10).
  - **F2:** the planted d = 0.5 is 0.5 × the expected SD of a synthetic paper's mean on S.
  - **F7:** "estimate within 0.05 bits" is read as the **median |error| over 200 chains** ≤ 0.05.
    A single 200-step chain has sampling error of about that size.

---

## Amendments (after the freeze; dated; none changes a standard)

### Amendment 1 (2026-12-11, before any screening value was computed)

**Decisions by the user (2026-12-11):**
- **A1.1 Split (§2.4).** The 199 C1 AI papers are split exactly as F6 tested them
  (`wb_core.split`, seed 20261208; A 98 / B 101). oai-0151, which has no C1 pair (its match is
  under the 1,500-token floor) but has 2 predecessors, is placed by its own seeded coin,
  `default_rng([20261208, 151])`: A if the draw is < 0.5. This leaves the tested split unchanged;
  only its C2 pair is affected.
- **A1.2 S7(a) halves.** Every document, single- or multi-segment, is cut at the midpoint of its
  windows in document order: the first ⌊n/2⌋ windows, then the rest. Segment labels are kept, so
  no window or per-segment reading crosses a segment cut. S7(a) runs over the half-A C1
  documents (each AI paper and its matched human). Both halves of a document are scored against
  its C1 pair's Ref.

**Implementation details fixed by Claude** (§3–§7 leave them open; these are recorded before any
screening value exists):
- **A1.3 Seeds (§3).** Each test uses `prf_contrasts.seed(contrast, variant, scope, ...)`. The
  contrast id is 11 for C1 on half A and 12 for C2 on half A; half B will use 21 and 22. The
  scope is `all`, `resid` or `no_pdf`. S7(b) uses `seed(11, 'ph', 'all', 7)`. The bootstrap uses
  `default_rng([20261208, 41])` and the halvings use `default_rng([20261208, 42])`.
- **A1.4 Families.** S1's p_wy is max-T over the 10 screened scores. B0 (4 scores) and K4 (3) are
  tested within their own families and reported, as in the fixtures.
- **A1.5 S2(b).** Eligibility is read from `results/wb_fixture_power.csv`: F4 power ≥ 0.8 with
  every B0 score ≤ 0.2. On 2026-12-09 only k5_HS was eligible. Its information overlap is the
  Spearman ρ between its per-pair differences and those of the comparator, which is the B0 score
  that gives the S2(a) comparator |d|.
- **A1.6 S3.**
  - **resid:** each document-level score is residualised on the document's `math_per_1k_words`
    and `punct_fraction` (from `prf_documents.csv`). The fit is a pooled OLS per variant over the
    half-A documents scored, AI and human together, through `prf_contrasts.residualise`. The
    paired test is then rerun.
  - **no_pdf:** `prf_contrasts.SCOPE_FILTER['no_pdf']` is applied to the AI paper and to its
    humans. The scores are not recomputed (the field is unchanged). The test is per score
    p_perm < 0.05.
  - **Topic floor:** `prf_contrasts.topic_floor` over the ℱ papers' `ph` scores. An ℱ paper scored
    in several pairs takes the mean of its scores.
  - **prose:** each pair's Ref is rebuilt from the `prose` documents of the same field papers.
- **A1.7 S4.**
  - The bootstrap resamples half-A C1 pairs 2,000 times.
  - A halving splits the half-A C1 pairs at random into two halves of ⌊n/2⌋ and the rest. A
    candidate's sign agrees in a halving when d has the full-sample sign in both halves.
  - The battery check is the Spearman ρ of |d| over the 10 screened scores between the two halves,
    with the median taken over the 200 halvings.
- **A1.8 S7(b).** "Log document length" is the log of the document's `n_tokens` in the variant.
  The residualisation is OLS within each group (AI, human) over the half-A C1 documents. The test
  is the C1 paired test, which must keep the sign with p_perm < 0.05.
- **A1.9 S5.** The peak RSS of the screening process is recorded. Above 1.2 GB, every candidate
  fails S5.
- **A1.10 Pictures (§7).** Until W5 has run, the pictures use half-A documents and ℱ only; no
  half-B document is looked at. In the example-pair rule, "the winning score" is the (H, S) winner.
  If there is none, it is the B0 score that gives the (H, S) comparator (the largest |d| among
  z_H, z_S and Δ_HS).

### Amendment 2 (2026-12-11, after the first screening run; changes no standard)

- **What went wrong.** The first screening run (21:29; card and log kept as
  `results/logs/wb_screen_run1_2026_12_11.*`) carried out S7(b) as plain OLS residuals within each
  group. Each group's own intercept also removed that group's mean, so the AI − human
  difference was zeroed by construction: every score's S7(b) d came out near 0 (k1_S, for
  example, went from +2.02 to +0.01). That made S7(b) unpassable for any score, which is not
  what the standard means: it asks whether the result survives adjustment for length.
- **The correction.** Each score is adjusted for log length with a slope fitted within each
  group (AI, human), centred on the pooled mean log length:
  s′ = s − β_g · (log n − mean log n). This keeps the group difference net of length. The test is
  unchanged: the C1 paired test, same sign, p_perm < 0.05.
- **Effect on the selection: none.** In run 1 every screened score already failed S2 or S7(a)
  (or both), independently of S7(b). **Rerun (21:38): confirmed.** Every score and every other
  column is identical to run 1. S7(b) now passes for 7 of the 10 screened scores, but no screened
  score passes overall, so the selection is unchanged.

### Amendment 3 (2026-12-11, before W5 was run; changes no standard)

- **S6:** the user judged **B0 with K4 legible** as the headline (2026-12-11), and gave the go for
  W5.
- **A3.1 What is confirmed.** No screened score passed, so the winners in §5.4 are B0 with K4: the
  7 scores b0_zH, b0_zS, b0_zM, b0_dHS, k4_pH, k4_pS and k4_pM. Westfall–Young max-T is taken over
  these 7 as **one family** ("over the winners only"). No screened score is computed for, or
  reported on, half B.
- **A3.2 Direction.** Each score is tested in the direction of its sign on half A (C1 `ph`), with
  `wb_core.paired_onesided`.
- **A3.3 Scoring.** Half-B documents (`ph`) are scored against one frozen Ref built from all 274
  ℱ papers. No half-B document is in ℱ, so nothing is left out.
- **A3.4 Pass, per score.** All of: one-sided p_wy < 0.05 on half-B C1; directional paired PoS
  ≥ 0.70 (the share of pairs whose difference has the screened sign, ties ½); and on half B's C2
  pairs, the same sign with |d| ≥ 0.3.
- **A3.5 Seeds.** C1 uses `prf_contrasts.seed(21, 'ph', 'all')` and C2 uses `seed(22, 'ph', 'all')`.
  The bootstrap CI on half-B C1 uses `default_rng([20261208, 51])`.
- **A3.6 Reported in every case (descriptive, not criteria).**
  - Half-B d with its 95% bootstrap CI.
  - **All pairs:** half A as screened (leave-own-pair-out, from `results/wb_scores.csv`) together
    with half B (frozen field). This is a two-sided test, max-T over the 7, using
    `seed(31, 'ph', 'all')` for C1 and `seed(32, 'ph', 'all')` for C2.
- **A3.7 Run once.** `wb_confirm.py` refuses to run if `results/wb_confirm.csv` already exists.

### Amendment 4 (2026-12-13, before any trimming value was computed; changes no standard)

**Decisions by the user (2026-12-13):**
- **A4.1 ρ (§8).** |Spearman ρ| ≥ 0.8 must hold **within the AI papers and within the human
  papers**, with the same sign. Pooled ρ is reported, not used.
- **A4.2 Leftovers.** A reading that is neither merged nor retired, and that PRF did not claim, is
  **"not kept, unresolved"**. It is outside the kept set, but it is not described as null.
- **A4.3 Non-English papers.** The frozen results stand as run. A post-hoc sensitivity table,
  labelled as such, is added without the two papers in A4.9.

**Details approved with the plan (2026-12-13):**
- **A4.4 Families (all 17 readings):**
  - levels: level_H, level_S;
  - M: level_M, step_M;
  - lemma: level_H_lemma, events_per_window;
  - motion: step_S, step_H;
  - MM: occupancy_mean_z, burst_share_z, lemma_gap_cv_z, r2_mean_z, r2_sd_z;
  - covariates: math_H, math_S, math_M, punct_fraction.
- **A4.5 By construction.** level_H, level_S and level_M stay, because the confirmed headline is
  built on them. Another reading in their family that meets A4.1 with one of them merges into it
  **even if its PRF |d| is larger**. This is an exception to §8's "stronger member" rule, and it
  matters for step_M (PRF d −1.38 against level_M's −1.09).
- **A4.6 Documents.** ρ uses `ph` document means of the 99 half-A AI papers and of the 274
  half-A human papers of ℱ. d uses the 98 half-A C1 pairs.
- **A4.7 TOST.** The 90% CI is a percentile bootstrap of PRF's C1 d over pairs, 2,000 resamples,
  `default_rng([20261208, 61])`, the same resamples for every reading. Retired = the CI lies
  strictly inside ±0.3.
- **A4.8 Order of the statuses.** By construction → covariate → merged → retired → kept (if PRF
  claimed it) → not kept, unresolved. A merge is into the strongest qualifying family member (PRF
  C1 |d|). An MM reading that would be kept goes to **M's supporting map** (R3) and is not counted
  in the 4–5.
- **A4.9 What was found in the data.** hum-match-0151 (in ℱ; the match of oai-0558, half A) is a
  **French** paper whose accented letters were lost (3,869 replacement characters), tagged by an
  English tagger. A function-word scan of the 796 `ph` texts found one more non-English paper,
  hum-pred-0275 (half B, a predecessor of oai-0131). Two English half-B predecessors have
  encoding damage: hum-pred-0014 (1,559 characters) and hum-pred-0138 (36). They are recorded and
  not removed.
- **A4.10 The sensitivity arm.** B0 and K4 are recomputed on both halves without the two
  non-English papers (out of ℱ and out of the pairs), and the ledger without hum-match-0151 and
  its pair. It is **post-hoc**, gives no new pass or fail, and does not replace W4 or W5.
- **A4.11 Standing of the ledger.** PRF's claims and |d| were computed on all 199 pairs, so they
  include half B. The ledger is a descriptive reduction of the reading set, not a new
  confirmation.

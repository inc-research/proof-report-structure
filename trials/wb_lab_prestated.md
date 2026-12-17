# WB lab pilot: does the pattern extend beyond one laboratory? (FROZEN on 2026-12-14)

**Status: FROZEN on 2026-12-14, at the user's go. No pilot PDF had been built and no matched comparison
computed.** Both conditions hold:
1. the user signed §10 as written: **done, 2026-12-14**;
2. the fixtures in §8 pass: **done, 2026-12-14** (§8.1).

The freeze is its own commit. After that, changes are dated amendments.

**Changed after the signature, before the freeze, with the user's approval (2026-12-14): two stages.**
All 80 papers already have every reading on file, so the comparison does not need a full rebuild.
- **Stage 1** uses those existing readings. They mix formats: 9 of 10 Google papers and 2 of 4
  Anthropic papers were read from PDF, and every OpenAI and human paper from LaTeX.
- **Stage 2** reads H, S and M with every paper on PDF, to show whether stage 1 survives a common format.
- The six signed points are unchanged. The map readings now rest on stage 1 alone.
- **68 new PDF builds, not 66:** `ant-003` and `ant-004` had also been read from LaTeX.
- **A separate store, not a tag in the main manifest.** PRF seeds its shuffles by a document's place in
  the sorted manifest, so one added row would change later documents' draws.

Board: `WHITEBOARD.md` §15, D8. Match list: `trials/wb_lab_match.py`, from metadata only.

## 1. Questions

- **Q-A, extension.** Do the Google and Anthropic reports differ from their matched human papers
  in the same direction as the main corpus, and does that hold when every paper is read from PDF?
- **Q-B, difference.** On H, S or M, do the Google reports differ from OpenAI reports of similar field
  and length?
- **Q-C, route.** How far does reading a paper from PDF instead of LaTeX move each reading?

**Not asked:** which laboratory writes better, which is closest to human writing, or how to recognise a
laboratory's text.

## 2. What was already known

**This pilot is not blind, and cannot confirm anything independently.**
- All 14 papers were in the main corpus, and their readings have been seen, nine of Google's and two
  of Anthropic's from PDF.
- `WB_LABS_INTERNAL.md` showed all 14 below the human field's mean on S. It also showed Google lower
  than OpenAI on H (median z −3.31 against −0.89).
- **What is new:** the common route, the fixed matching, and the PDF readings of 26 OpenAI, 40 human
  and 2 Anthropic papers.

## 3. Units

| group | papers | matched to |
|---|---:|---|
| Google | 10 | 2 OpenAI papers each (20) |
| Anthropic | 4 | 2 OpenAI papers each (8; two are shared with Google's list) |
| OpenAI | 26 distinct | as above |
| human | 40 | each AI paper keeps its own matched human paper from PRF |

- **Matching** minimises the difference in length within a discipline. The list is
  `results/wb_lab_match.csv` and does not change after the freeze.
- **Five Google papers are strict matches** (theoretical computer science). The other five (four in
  game theory, one in learning theory) have no OpenAI paper in their discipline. They are matched to
  theoretical computer science and called **loose**.
- **Google's length matches are close:** every ratio is at most 1.23.
- **Anthropic's are not.** Its two computer-science papers match within 1.10. Its two mathematical
  physics papers are 1.8 to 9.4 times as long as their OpenAI matches.
- **Why two and not three:** with three, the worst Google length ratio rises to 1.51 and power barely
  improves (§7).
- **Families.** Some OpenAI papers are companions from one result family. They are not independent,
  and the family is listed beside each.

## 4. Stages and readings

| | stage 1 | stage 2 |
|---|---|---|
| source | `results/prf_documents.csv`, as published | new PDF readings, plus PRF's own for the 12 already built (10 Google, with goo-010's PDF version, and 2 Anthropic) |
| format | mixed | **PDF for every paper** |
| H, S, M on `ph` | yes | yes |
| `prose` sign check | yes | no |
| Coverage and Clustering, raw and shuffle-adjusted | yes, descriptive | no |

- **Text and windows** are exactly PRF's: the same converter (`prf_ir_pdf`), segment rule and exclusion
  floor, and r = 40.
- **Raw and adjusted map readings** are always shown together.
- **Which stage decides.** On H, S and M, stage 2 decides. If the stages disagree on whether the bar
  (§5.1) or the four conditions (§5.2) are met, both are reported and the conclusion follows stage 2.
- **The map readings mix formats,** and the appendix must say so wherever it shows them.
- **The reference field is not used.** It was built mostly from LaTeX, so z and percentiles would mix
  formats again.

## 5. Analysis

Every comparison uses **the paired difference**: an AI paper's reading minus that of its own matched
human paper. §5.1 and §5.2 are run once per stage.

### 5.1 Q-A, extension

- **Reading:** per laboratory and axis, the number of papers below their matched human paper.
- **Google extends the pattern on an axis if at least 9 of 10 are lower.** That gives an exact
  one-sided sign p of 0.011, which passes Bonferroni over three axes (0.0167). Eight of 10 would not
  (0.055).
- **Anthropic:** the count out of 4 only, with no p-value. Even 4 of 4 would give 0.0625.
- **How often would the bar be met if Google followed the main pattern exactly?** Using the main
  corpus shares (97%, 92% and 82% of pairs): **S 0.97, H 0.79, M 0.45.** Missing the bar on M would
  therefore say very little.

### 5.2 Q-B, Google against OpenAI

- **Statistic:** per Google paper, its paired difference minus the mean of its two OpenAI matches',
  averaged over the 10 papers and divided by the pooled SD of all 30 paired differences.
- **Null:** within each set of three, the Google label is reassigned at random (5,000 draws).
  Two-sided, max-T over the three axes.
- **A difference is reported only if all four hold:**
  1. adjusted p < 0.05;
  2. the sign survives leaving out any one Google paper;
  3. the sign is the same in the five strict matches alone;
  4. the same contrast on the matched human papers is less than half as large. This asks whether the
     human papers, and not the reports, produce the gap.
- **Anthropic:** the four values are shown. There is no test.

### 5.3 Q-C, route

- For the 69 papers that have both routes (the 68 new builds and goo-010): PDF minus LaTeX on H, S and M.
- **Reported:** the median shift for AI and human papers, and the shift in the paired AI–human
  difference over the 26 OpenAI pairs, in units of the main corpus's pooled SD.
- **If that last shift reaches 0.3 SD on an axis,** the paper's route limitation must say so for that
  axis. The main results are not recomputed.

### 5.4 Pictures

- **One figure:** each paper's paired difference on H, S and M in both stages, with its two OpenAI
  matches beside it, and its Coverage and Clustering from stage 1.
- **Map timelines, one paper per laboratory,** in the style agreed for the main text. The paper is the
  one nearest its laboratory's median on M and adjusted Coverage, in SD units; ties go to the lower id.

## 6. Permitted conclusions

| outcome | what may be written |
|---|---|
| Google meets the bar on an axis | "The direction also appears in ten reports from a second laboratory." |
| Google misses the bar | "The pilot did not establish the direction there", with the count and the chance from §5.1 |
| Q-B meets all four conditions | "These ten reports differ from matched OpenAI reports on this axis." Never "Google writes..." |
| Q-B does not | "No difference was established." **Never "the laboratories are alike"** |
| Anthropic, any outcome | the count, called an illustration |

- **The pilot is reported whatever it shows,** including if it weakens the main result.
- **No ranking** of laboratories, and no "better" or "worse" (W5).
- **It does not remove the era confound.** Every AI report is still from 2026.
- **Placement:** an appendix, with one sentence in Limits. This replaces the Q6 rule for this pilot
  only; `WB_LABS_INTERNAL.md` stays internal.
- **Disclosure:** the analysis was prepared with Claude, which is made by Anthropic, one of the
  laboratories compared. The paper must say so.

## 7. Power

Synthetic data, one shifted axis of three, 10 papers (`results/wb_lab_power.csv`):

| true difference | 1 OpenAI match | **2 matches** | 3 matches |
|---|---:|---:|---:|
| 1.0 SD | 0.38 | **0.54** | 0.63 |
| 1.5 SD | 0.76 | **0.91** | 0.95 |
| 2.0 SD | 0.97 | **0.99** | 1.00 |

Only a large difference can be detected reliably. These figures cover the p-value alone, so the chance
of meeting all four conditions is lower.

## 8. Checks before the freeze, and stops

**Before the freeze, on synthetic data or metadata only:**
- **F1:** the §5.2 test rejects in at most 7.5% of null batteries.
- **F2:** the label reassignment reproduces a hand-worked case.
- **F3:** the analysis gives identical output when rerun.

**During the run:**
- **The corpus stays intact.** The pilot writes only to its own store. Each step compares a hash of the
  main manifest, checksums and result tables before and after.
- **Conversion check.** For each new PDF build, the words are compared with the LaTeX build. If word F1
  is below 0.90, the document is inspected and reported. Any exclusion is decided before its readings
  are opened, and its whole set is dropped.
- **Stop.** If the 26 OpenAI papers no longer fall below their human papers on S in at least 70% of
  pairs when read from PDF, stage 2 is not a usable instrument. Its Q-A and Q-B are then not read, stage
  1 stands with its formats mixed, and all of that is reported.
- **Cost.** About 25 minutes for stage 2. One heavy job at a time, inside the 1.2 GB guard. The user gave
  the go for both stages on 2026-12-14.

### 8.1 Outcome of the checks (2026-12-14)

- **F1:** 5.2% of 2,000 null batteries reject (gate 7.5%). PASS.
- **F2:** the hand-worked statistic matches, and p is 0.665 against 0.667 by full enumeration. A planted
  shift on one axis is reported, and the same shift in the human papers blocks it. PASS.
- **F3:** identical output on rerun. PASS.
- **F4, added:** the reading code reproduces PRF's published H, S and M for `hum-match-0029`, which is
  not in the pilot, to within 1e-9. PASS.
- **Timing,** on five papers outside the pilot (`results/wb_lab_cost.csv`): 10 s per paper to build and
  tag. That run included the shuffles, which stage 2 drops; H, S and M alone take 4 s per segment. Word
  F1 was 0.966 to 0.994, and the peak 728 MB. Their readings were deleted unopened.
- **Both analysis stages were run on random numbers only.** An earlier version printed Q-A after a stop
  and skipped Q-C; that was fixed.

## 9. Files

`trials/wb_lab_match.py` and `wb_lab_pilot.py` (done; the §5.4 figure is drawn after the analysis),
`results/wb_lab_*.csv`, `figures/wb_lab_01_pairs.png`, `WB_LAB_RESULTS.md`.

## 10. Signed by the user, 2026-12-14

1. **Two OpenAI papers per paper,** not the three first proposed.
2. **The five loose Google papers stay in,** reported separately as well.
3. **Anthropic is shown as counts only,** and its two poorly matched physics papers stay in, marked.
4. **The bar of 9 in 10** for "extends".
5. **The pilot is published whatever it shows,** as an appendix.
6. **The disclosure about Claude.**

## Amendments

**Amendment 1 (2026-12-14, the user's decision, written before any stage 2 reading was opened):
repair failed conversions.**
- Four of 68 PDF builds fell below the 0.90 word-F1 bar (§8): `oai-0330` (0.017), `oai-0493` (0.023),
  `hum-match-0014` (0.029) and `hum-match-0011` (0.370). These are converter faults; the right papers
  are on disk. The plan allowed for exclusion only.
- **Each may be repaired in the pilot's own code.** `prf_ir_pdf.py` and the main corpus do not change,
  and the repair applies to these four papers only.
- **The test of a repair is the same 0.90 bar,** against the LaTeX words. Readings play no part in it.
- **A paper that still fails is dropped with its whole set.** If that leaves Google with fewer than 10
  papers, the bar in §5.1 becomes the smallest count whose one-sided sign p is at most 0.0167.

**Amendment 2 (2026-12-14, the user's decision): the map joins stage 2. Added after stage 1 was seen.**
- **Why:** in stage 1, adjusted Coverage and Clustering were below the matched human paper in 8 and 9
  of 10 Google reports, but in only 3 and 3 of the 26 OpenAI reports. Stage 1 mixes formats, so the
  format could be the cause.
- **What:** Coverage and Clustering, raw and adjusted, on `ph` from PDF for every paper. They use 200
  sentence-shuffle draws, and each paper takes the seed index of its LaTeX version. The other 12
  papers keep PRF's values.
- **Status:** still descriptive: counts per laboratory, with no p-value and no bar. The route shift
  (§5.3) is also reported for the four map readings. Stage 2 now decides for the map too.
- It must be described as prompted by stage 1's result.

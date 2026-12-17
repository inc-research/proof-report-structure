# PRF — pre-stated readings (FROZEN 2026-11-26)

Brief: `prove/gs_BRIEF_proof.md`. Plan: [private working note, path removed in the public copy].
Pre-processing: `prove/PRF_PREP_AUDIT.md`, gates `trials/prf_fixtures.md`.

**Status: FROZEN on 2026-11-26**, in the commit that sets this line. All three conditions hold:
- `prf_fixtures.py` passes on the full corpus: 13/13 on 669 documents (commit 2191628);
- the human catalog is built (commit 4b529d7) and approved by the user on 2026-11-26: all
  574 rows;
- the user signed off the choices in §9 on 2026-11-26.

After freezing, nothing is tuned. No real reading has been computed before this freeze. Any later
change is a dated amendment in a section appended at the end, with its reason; the sections
above are not edited. Pre-processing fixes to the human documents (fetch, build) are not
amendments, as long as they pass the same fixtures; they are logged in `prove/PRF_PREP_AUDIT.md`.

**The question.** How does the way AI-lab proof reports communicate a mathematical result differ from
the way human proof papers do? This is a differential description, not a generator classifier. The
framework reads two things:
- the *packaging*: grammatical variety and co-occurrence (H, S);
- the *placement of returns*: M, Multiple_M and the component signature.

Every reading is computed by the frozen core (`takeX/`, `core-v1`) through the PRF registry.

---

## 1. Corrections to the plan, forced by the pilot

1. **`prose` drops a paragraph on an object count, not a character count.**
   - A paragraph is dropped when its math objects outnumber its prose words.
   - A character share differed by route: a LaTeX payload such as `\mathcal{C}` is longer than its
     PDF rendering "C". `prose` word counts for goo-010 were 7,275 from LaTeX against 10,007 from
     PDF; with object counts they are 10,057 against 10,472.
2. **The unit is a fixed-length segment, not the document.**
   - `ph` lengths run from 710 to 56,652 words; OpenAI alone spans 710 to 53,942.
   - Length moves schema counts (EXPERIMENT_GUIDE §1.3).
3. **The PDF route is calibrated, not trusted.** On goo-010, the PDF route against LaTeX shows:
   - prose word F1 0.984 and word order 0.982;
   - H Δ 0.002, S Δ +0.035, M Δ −0.006 (`ph`, r = 40);
   - math-channel distinct objects 74 against 103, because the PDF flattens font distinctions.
   - About 5% of prose words sit inside math objects on the densest PDF papers (goo-007).
   - Hence §6.3.
4. **ant-001 and ant-002 do have bibliographies** (92 and 126 entries, alphabetic keys such as
   `[AGHP92]`). An earlier draft said they had none; the PDF converter had missed both lists:
   - ant-002's list sits early (p. 12 of 70, 9 pt small caps) and was read as body text;
   - ant-001's references block never closed and swallowed the appendices, which were missing
     from the corpus (`ph` 70k -> 137k characters once restored).
   - Both are fixed (`prf_ir_pdf`, commits 80a29c5 and 2191628). They take part in C2 like any
     other paper with a resolvable predecessor.
5. **The repo docs are too short for document-level tests.**
   - Google READMEs have a median of 304 words; four repo docs are under 300.
   - That stratum is pooled per lab and read descriptively only.
6. **Inline code in PDFs.** A monospace space had become its own code placeholder, and Lean
   listings set with symbol-font characters were read as running text (ant-001 carried 1,144
   `Cq`, now 29). Fixed in `prf_ir_pdf` (commit 2191628); among the PDF-route papers only
   ant-001, ant-002 and goo-007 changed text. Full-corpus fixtures: 13/13.

## 2. Units

**Corpus.**
- **AI papers:** 186 OpenAI (Lean-formalized; includes oai-0738, VP≠VNP, and the current
  edition oai-0564, Taming), 10 Google Cogentic, and 4 Anthropic (2 Hexagon, ETH, VP≠VNP).
- **Human papers:** `prove/catalog_human.csv`, once approved.
  - `human_pred`: for each AI paper, its 3 most-cited references that resolve to an arXiv paper
    before 2022-11-30.
  - `human_matched`: one paper per AI paper, from the same arXiv categories, 2010-01 to 2022-11,
    with pages within ±25% of the AI paper. When six ±25% draws fail, six more draws at ±40%
    (a separate per-report seed); this applied to 4 long papers (oai-0126, oai-0281, oai-0588,
    oai-0712). The tolerance used is recorded per row and reported.
- **AI repo docs:** 13 Anthropic, 8 Google, 1 OpenAI. Pooled stratum (§1.5).

**Segment.**
- Cut each `ph` document into consecutive segments of **5,000 tokens**. Each cut falls at the
  paragraph boundary nearest the 5,000-token mark.
- The same paragraph cuts are applied to `prose` and `spoken`, so a segment is the same passage in
  every variant.
- A document contributes `min(4, ⌊T / 5000⌋)` segments, taken evenly across the body: front,
  middle and back.
- A document of 1,500–5,000 tokens contributes one segment of its full length, flagged `short`.
- A document under 1,500 tokens is excluded from tests.

**Document reading.** The mean of its segments' descriptors (Rule 1: descriptors are pooled, never
signals). The document is the unit of replication; the corpus supplies the power.

**Variants.**
- `ph` is primary.
- `prose` is the layout robustness check, as in surfaceX1.
- `spoken` is the math-as-language stratum, read separately (§4, C5). It takes the level layer
  and observed component values only, with no P1/P0 draws (§9.3).

**Radius.** r = 40 token windows are primary. Symbol windows (k = 75) are the punctuation
robustness check.

## 3. Readings (per segment)

### 3.1 Level layer (GS_CORE §2.2–2.3)

- **Levels:** `level_H`, `level_S`, `level_M`.
- **Step sizes:** `step_H`, `step_S`, `step_M`.
- **Lemma channel:** `level_H_lemma`.
- **Density:** `punct_fraction`, `events_per_window`.

### 3.2 Component layer (GS_CORE §2.4), each against its own P1 and P0

- `occupancy_mean`, `burst_share`, `lemma_gap_cv`, `r2_mean`, `r2_sd`.
- **Primary form:** the P1 z, i.e. real text against its own sentence shuffle.
- **Secondary form:** the observed value.
- **Draws:** 200 P1 and 200 P0 per segment. Seeds are `[SEED=20261126, family, doc_index,
  segment, draw]`.

### 3.3 Math layer (new; descriptive covariates and channel readings)

- **Density:** `math_per_1k_words`, `display_share` (display ÷ all objects), and `math_tokens_per_object`.
- **Math channel** (math objects only, 10-class alphabet, r = 20): `math_H`, `math_S` and
  `math_M`. `math_M` is the return mass of named objects (identifiers, sets, functions).

### 3.4 Provenance layer (document level, descriptive)

- `refs_per_1k_words`, `cites_per_1k_words`.
- `pre2022_ref_share`, `no_bibliography` (0/1).
- `human_involvement`, coded from the source's own statement:
  - **none:** "no human interaction other than the initial prompt";
  - **check:** the result was checked or prompted by a human;
  - **edit:** the text was "human edited for readability";
  - **unstated.**

## 4. Contrasts

**C1 — AI against matched human, the primary test.**
- **Pairs:** each AI paper with its matched human paper.
- **Statistic:** per descriptor, the median paired difference, standardised by the pooled
  within-group SD.
- **Null:** label swap within pairs, 5,000 draws.
- **Multiplicity:** Westfall–Young max-T over the §3.1–3.3 descriptors (17), within C1.

**C2 — AI against its own predecessors: the same problem, before and after.**
- **Pairs:** each AI paper with the mean of its predecessors (1–3).
- **Statistics and null:** as C1.
- Only AI papers with ≥ 1 predecessor take part. The reach is reported.

**C3 — between labs (directions unless the criteria in §5 hold).**
- **Subsamples:** OpenAI against Google, and OpenAI against Anthropic papers. OpenAI is subsampled
  to the other lab's n, matched on discipline and length band. That gives 500 seeded subsamples,
  and the contrast is reported as a distribution over subsamples.
- **Topic floor:** the same contrast on the *matched human papers* of the same subsample, i.e. the
  human papers matched to those OpenAI papers against those matched to the other lab's.

**C4 — single cases (descriptive).**
- **oai-0612 (quasi-Riemann hypothesis), the only manuscript stated to be human edited:** its
  segment readings against the OpenAI distribution in its discipline.
- **VP ≠ VNP across labs (oai-0738 against ant-002):** the same problem written by two labs.
  Component z of each against the other's distribution.

**C5 — math as language.**
- **Statistic:** per document, `M(spoken) − M(ph)` and `burst_share(spoken) − burst_share(ph)`:
  how much of word return is mathematical vocabulary.
- **Test:** AI against matched human, as C1.

**Deferred.** Formalized against unformalized OpenAI manuscripts (186 against 575) waits until the
575 are built. It will need its own pre-statement.

## 5. Criteria

**An AI–human difference in communication** is claimed for a descriptor only if all hold:
1. C1 `p_wy < 0.05`;
2. the same sign in C2, with |standardised difference| ≥ 0.3;
3. the same sign in `prose` as in `ph`;
4. it survives dropping the PDF-route papers (§6.3);
5. it keeps its sign after residualising on math density and punctuation (§6.1);
6. it exceeds the topic floor (§6.2).

**A lab difference** is claimed only if all hold:
1. ≥ 95% of C3 subsamples give the same sign;
2. the human topic-floor contrast is below half the AI contrast in ≥ 95% of subsamples;
3. it is not driven by one paper: the sign survives leave-one-out on the smaller lab.

Otherwise it is reported as a *direction*.

**Kill.** If no descriptor meets the AI–human criteria in C1 and C2, the record reads: *at segment
scale, AI-lab proof reports are not distinguishable from human proof papers on the core
descriptors.* The descriptive layers (§3.3–3.4) are then reported without a claim.

## 6. Confounds and their controls

**6.1 Math density.**
- Placeholders are about 97% PROPN/NOUN. Math density therefore shifts the POS distribution, and
  so H, as punctuation did in the seam study.
- Each descriptor is residualised on `math_per_1k_words` and `punct_fraction`, per segment. The
  residualised reading must keep its sign (criterion 5).
- Symbol windows (k = 75) are reported alongside.

**6.2 Topic.**
- **Floor:** among human papers, the same-discipline and different-discipline distance ratio (T0
  style) on each descriptor.
- An AI–human difference must exceed the different-discipline spread among human papers.
- The positional descriptors were close to topic-free in T0: R1 1.11, R2 1.06.

**6.3 Route.**
- 11 papers (9 Google plus ant-001 and ant-002) are PDF-only.
- Every C1–C3 result is recomputed without them.
- S differences under 0.04 from those papers are not read; that is the goo-010 calibration.
- The math channel is not compared across routes.

**6.4 Era and house style.**
- The human papers are 2010–2022 and the AI papers 2026; LaTeX conventions differ (`cleveref`,
  theorem styles).
- References are rendered "[1]" / "1" in every route, so citation style does not reach the tagger.
  Era is otherwise not controllable, and is stated as a limit.

**6.5 Replicate floor.**
- OpenAI result families (companion manuscripts) are same-generator, same-topic pairs.
- Their within-family spread is reported beside every OpenAI-involving contrast.

**6.6 Human involvement.** Results are reported with and without papers coded `edit` or `check`.

## 7. Budget (2 cores, 2.7 GB RAM)

- Null cost measured in the pilot: about 0.15 s per draw for 12.5k tokens, so about 0.06 s per
  draw for a 5,000-token segment.
- About 1,520 segments (AI 432, counted from the built corpus; human ≈ 1,090, estimated from the
  catalog's page counts at the AI median of 414 `ph` tokens per page) × 2 null variants (`ph`,
  `prose`) × 400 draws is about 20 CPU-hours, roughly **10 h on two cores**.
- `spoken` takes levels only, which is minutes. (Nulls on `spoken` would have added about 85%,
  not 50%: a `spoken` segment covers the same paragraphs as its `ph` segment and is a median
  1.73× as long.)
- Peak memory: one segment's tagging cache at a time; never the whole corpus in memory (the
  full corpus as views is ~4.8 GB against 2.7 GB).
- Only summaries are stored; no series or draws are cached (storage budget).

## 8. Outputs

- `trials/results/prf_segments.csv`: per segment and variant, every §3 reading.
- `trials/results/prf_documents.csv`: per document, the means and §3.4.
- `trials/results/prf_contrasts.csv`: C1–C5, with statistic, null, `p_wy`, sign checks and floors.
- `trials/PRF_RESULTS.md`: the write-up, with every claim checked against §5.

## 9. Choices settled by the user (2026-11-26)

1. **Segment length:** 5,000 tokens, at most 4 segments per document (§2). The median AI paper is
   12.5k `ph` tokens; 22 AI papers give one `short` segment; none falls under 1,500.
2. **Draws:** 200 P1 + 200 P0 per segment (§3.2). The draws set each segment's z only; p-values
   come from C1's 5,000 label swaps. 500 + 200 (about 18 h) was declined.
3. **`spoken`:** levels and observed values only, no nulls (§2, §7). C5 compares raw values and
   needs none.
4. **C3 subsamples:** 500 (§4). The ≥ 95% same-sign share is then fixed to about ±1%.
5. **Criterion 2 floor:** |standardised difference| ≥ 0.3 (§5).
6. **Repo docs:** descriptive only (§1.5). A test against human README-like text would need its
   own catalog and pre-statement.

---

## Amendments (appended after the freeze; §1–§9 above are unchanged)

**A1 (2026-11-29): the C1 max-T family.** §4 C1 says the family is "the §3.1–3.3 descriptors (17)",
but those sections list 20 readings. The family is the 17 that the count names:
- the 9 readings of §3.1;
- the 5 component readings of §3.2 (P1 z);
- the 3 math-channel readings of §3.3: `math_H`, `math_S` and `math_M`.

The three math-density readings of §3.3 (`math_per_1k_words`, `display_share`,
`math_tokens_per_object`) are covariates, as the §3.3 title says. They are reported but not tested
within C1. `math_per_1k_words` is already the residualisation covariate in §6.1.

*Reason:* the stated count did not match the list. The user resolved the mismatch on 2026-11-29,
before any reading was computed.

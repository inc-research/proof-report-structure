# WB fixtures (wb_prestated.md section 9)

*Run 2026-12-09 13:44, 1750 s; 200 null batteries, 100 per plant, 2000 swaps, 100 pairs and a 60-paper field per battery.*

**Overall: FAIL (9/10).**

| gate | what | value | pass |
|---|---|---|---|
| F1 | null: one generator, max-T family-wise rate (screened 10) | 0.050 (B0 family 0.040; 200 batteries) | PASS |
| F2 | planted shift d = 0.5 on S: B0 power on that axis | 0.64 | FAIL |
| F3 | planted shape difference: power reported per candidate | see the power table | PASS |
| F4 | planted spread-only difference: power per candidate | B0 max power 0.02; S2(b)-eligible: k5_HS | PASS |
| F5 | leave own pair out: AI paper identical to its matched human | max |diff| 0.0e+00; own humans in field: False | PASS |
| F6 | split: same seed, same split; per discipline |A - B| <= 1 | identical True; worst |A-B| 1; 199 C1 papers, A 98 / B 101 | PASS |
| F7 | K7 entropy rate on a planted 3-state chain, 200 steps | true 1.422 bits; median |error| 0.034; mean error -0.016 (200 chains) | PASS |
| F8 | K8 fixed recurrence rate (60-point paths) | achieved RR 0.1000-0.1000 | PASS |
| F9 | determinism: two runs, byte-identical scores | identical True | PASS |
| F10 | the core is untouched (core_snapshot --check) | core intact: 201 files match | PASS |

## Power per score (rejection rate at p_wy < 0.05 within its family)

| score | F2 shift d=0.5 on S | F3 shape: bimodal S windows | F4 spread: AI window SD x0.8 (all axes) |
|---|---:|---:|---:|
| b0_zH | 0.00 | 0.02 | 0.00 |
| b0_zS | 0.64 | 0.03 | 0.02 |
| b0_zM | 0.00 | 0.03 | 0.01 |
| b0_dHS | 0.03 | 0.03 | 0.00 |
| k4_pH | 0.00 | 0.01 | 0.01 |
| k4_pS | 0.67 | 0.03 | 0.02 |
| k4_pM | 0.01 | 0.03 | 0.01 |
| k1_H | 0.01 | 0.00 | 0.00 |
| k1_S | 0.02 | 0.08 | 0.00 |
| k1_M | 0.01 | 0.00 | 0.00 |
| k3_HS | 0.00 | 0.01 | 0.00 |
| k3_M | 0.00 | 0.00 | 0.00 |
| k5_HS | 0.00 | 0.02 | 1.00 |
| k6_H | 0.01 | 0.00 | 0.00 |
| k7_HS | 0.02 | 0.03 | 0.00 |
| k7_M | 0.00 | 0.00 | 0.00 |
| k8_HSM | 0.01 | 0.01 | 0.00 |

Families: B0 = b0_* (4), K4 = k4_* (3), screened = the other 10. S2(b) requires power >= 0.8 on F4 where every B0 score has power <= 0.2.

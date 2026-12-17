# Tagger hand check: plan (2026-12-15, written before any word was marked)

**Question.** H and S rest on an automatic tagger, en_core_web_sm, never checked on mathematical prose. Could its errors account for the differences between AI-lab reports and matched human papers?

**Sample.** One word from each paper of 198 matched pairs (396 words), drawn evenly from the segments analysed. Formula placeholders and punctuation are left out. The pair with a French paper (hum-match-0151) is left out. 24 words return later, to measure the marker's consistency: 420 in all, in 10 sets. Seed 20261216. SHA-256 of the key: `1a90f79dd09086222aeb15896276115152205549580699e3a63e230654817524`.

**Marking.** By the author, on `trials/tagger_check/marking.html`, with the source and the tagger's answer hidden. One class, and a second where it is just as defensible. The style of a passage may still hint at its source. `key.csv` stays unopened until marking ends.

**Error.** The tagger is wrong when its class is neither the first nor the second answer. "Cannot judge" is left out, and counted.

**Main result.** Extra error = error in the human papers − error in the AI-lab reports, in percentage points, with a 95% interval from 5,000 resamples of pairs.

**The bar, from `trials/wb_tagger_power.py`.** Adding random errors to the AI-lab reports alone closes the gap on S only at about 40 points of extra error. At 10 points d on S goes from −2.78 to −2.22, and on H from −0.84 to −0.79.
- Upper end of the interval below 10 points: **random tagging error does not account for the differences.** The limit in the paper is replaced by the result.
- Between 10 and 30: reported as a limit, with the numbers.
- 30 or more: the S result is reopened before anything is published.

**Also reported, with no bar:** error in each group; the count of each confusion; error counting only the first answer; the marker's agreement on the 24 repeats.

**Not covered.** Errors that follow a pattern, such as one class always read as another, can move H and S differently from random ones. The table of confusions is there to show them. One marker, not a trained linguist's panel.

**Stopping.** All 10 sets. If marking stops early, only whole sets count, at least 5, and the paper says so.

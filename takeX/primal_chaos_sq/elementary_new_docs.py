"""Elementary pipeline on two new documents (test_elementary/): raw text -> dense H, S, M series.

Both documents hold four essays. Essays 1-3 are identical text; essay 4 is human in the control and
ChatGPT 5.2 in the test document (operator brief, 2026-09-16). Construction is unchanged from the
pilot series (chaos_series.compute_series, r = 40, full windows only).

    .venv/bin/python primal_chaos_sq/elementary_new_docs.py
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.


def read_text(path):
    # Read exactly as the pipeline reads its inputs.
    return path.read_text(encoding='utf-8-sig', errors='ignore').strip()

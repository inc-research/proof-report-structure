"""surfaceX1 -- the minimal document registry (EXPERIMENT_GUIDE section 6, item 1) and shared helpers.

Reads surfaceX1_sequence_package/corpus_surfaceX1/manifest.csv instead of a hard-coded document
list. Tagging and event extraction are exactly elementary_new_docs.load_new_docs: the same
SchemaEventExtractor, the same read_text, the same leading-whitespace and event-order refusals, and
the same char -> token region mapping (searchsorted on spaCy token offsets), generalised from line
numbers to the manifest's region_chars and from 4 fixed essays to K regions.

Source data: Hugging Face dataset artnitolog/llm-generated-texts.
READ-ONLY with respect to takeX/.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import pathlib
import sys
import numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
CORE = ROOT / 'takeX' / 'primal_chaos_sq'
for p in (str(ROOT / 'takeX'), str(CORE), str(ROOT / 'trials')):
    if p not in sys.path:
        sys.path.insert(0, p)


class Slice:
    """The minimum a cs surrogate needs (same shape as seam_nulls.Slice)."""

    def __init__(self, name, tokens, event_positions, event_lemmas, sentence_of_token):
        self.name = name
        self.tokens = tokens
        self.event_positions = event_positions
        self.event_lemmas = event_lemmas
        self.sentence_of_token = sentence_of_token

    @property
    def T(self):
        return len(self.tokens)


def region_slice(view, lo, hi, name):
    """Tokens [lo, hi) of a document as a self-contained slice (seam_nulls.region_slice, K regions)."""
    ev = np.asarray(view.event_positions)
    m = (ev >= lo) & (ev < hi)
    lem = view.event_lemmas
    return Slice(name, [p for _, p in view.tokens[lo:hi]], [int(p) - lo for p in ev[m]],
                 [lem[i] for i in np.flatnonzero(m)],
                 np.asarray(view.sentence_of_token[lo:hi], dtype=np.int64))

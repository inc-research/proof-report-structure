"""PRF -- manifest-driven document registry for prove/corpus_proofs (the sx1_common pattern).

Tagging and event extraction are exactly sx1_common._build: the same SchemaEventExtractor, the
same read_text, the same leading-whitespace and event-order refusals, the same char -> token
region mapping. Two changes for corpus scale (storage / memory budget):
  * one cache file per document (trials/cache/prf/<doc_id>.npz), keyed by the document's SHA-256
    and region_chars, instead of one corpus-wide npz;
  * the tagger's in-memory Doc cache is cleared after each document (the core tagger keeps up to
    256 parsed Docs; at proof-report length that alone would exhaust 2.7 GB). This touches a
    runtime attribute only; no core file changes.
  * a document longer than CHUNK_ABOVE characters is parsed in paragraph-bounded chunks of at
    most CHUNK_CHARS (a single 640k-character parse exceeded 2.7 GB and was OOM-killed). Each
    chunk is parsed with at least CHUNK_CONTEXT characters of neighbouring paragraphs on both
    sides (the same nlp pipeline) and keeps only the tokens it owns; sentence ids are rebuilt
    from token.is_sent_start, which is what doc.sents is made of, and events come from the core
    extract() applied to the stitched tags. Without the context, cuts forced sentence breaks and
    changed POS on the 1-2 tokens next to a cut. Fixture G13 checks chunked == whole, array for
    array, on documents whose whole-document parse is cached.

    docs = load(tag='pilot')     # {doc_id: {'row', 'view', 'region_of_token', 'bounds', 'labels'}}
READ-ONLY with respect to takeX/.
"""

import hashlib
import re
import pathlib
import resource
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (str(ROOT / 'takeX'), str(ROOT / 'takeX' / 'primal_chaos_sq'), str(ROOT / 'trials')):
    if p not in sys.path:
        sys.path.insert(0, p)

import chaos_series as cs              # noqa: E402
import elementary_new_docs as end      # noqa: E402
from sx1_common import Slice, region_slice   # noqa: E402,F401

CORPUS = ROOT / 'prove' / 'corpus_proofs'
CACHE = ROOT / 'trials' / 'cache' / 'prf'
RES = ROOT / 'trials' / 'results'
SEED = 20261126
CHUNK_ABOVE = 500_000      # chars; every document at or below this is parsed whole
CHUNK_CHARS = 100_000
CHUNK_CONTEXT = 2_000
_EXTRACTOR = None


def extractor():
    global _EXTRACTOR
    if _EXTRACTOR is None:
        from gs_core_stage1 import SchemaEventExtractor
        _EXTRACTOR = SchemaEventExtractor('en_core_web_sm')
    return _EXTRACTOR


def manifest(tag=None):
    m = pd.read_csv(CORPUS / 'manifest.csv', dtype=str, keep_default_na=False)
    if tag is not None:
        m = m[m.tag.isin([tag] if isinstance(tag, str) else tag)]
    m = m.reset_index(drop=True)
    m['doc_index'] = np.arange(len(m))
    return m


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def summary(X, n_sym, n_ev, punct):
    d = np.abs(np.diff(X, axis=0))
    return {'n_windows': len(X),
            'level_H': float(np.nanmean(X[:, 0])), 'level_S': float(np.nanmean(X[:, 1])),
            'level_M': float(np.nanmean(X[:, 2])), 'sd_M': float(np.nanstd(X[:, 2])),
            'step_H': float(np.nanmean(d[:, 0])), 'step_S': float(np.nanmean(d[:, 1])),
            'step_M': float(np.nanmean(d[:, 2])),
            'H_zero': float(np.mean(X[:, 0] == 0)), 'M_zero': float(np.mean(X[:, 2] == 0)),
            'M_nan': float(np.mean(~np.isfinite(X[:, 2]))),
            'events_per_window': float(np.mean(n_ev)), 'punct_fraction': float(np.mean(punct))}


def paragraph_cuts(text):
    """Positions just after each blank-line run: always the first character of a token."""
    return [m.end() for m in re.finditer(r'\n\s*\n\s*', text) if m.end() < len(text)]


def paragraph_chunks(text, size=CHUNK_CHARS):
    """[(start, end)] covering text, each cut at a paragraph boundary, each <= size chars
    unless a single paragraph is longer."""
    spans, a, last = [], 0, 0
    for c in paragraph_cuts(text) + [len(text)]:
        if c - a > size and last > a:
            spans.append((a, last))
            a = last
        last = c
    spans.append((a, len(text)))
    return spans


def _tag_whole(ex, text):
    """The sx1 _build calls on one text: (tagged, events, token char offsets)."""
    if len(text) >= ex.tagger.nlp.max_length:
        raise AssertionError(f'{len(text)} chars exceeds spaCy max_length')
    tagged = ex.tagger.tag_document(text)
    events = ex.extract(text)
    spacy_doc = ex.tagger._doc(text)
    idx = [tok.idx for sent in spacy_doc.sents for tok in sent if not tok.is_space]
    del spacy_doc
    ex.tagger._cache.clear()                      # memory budget: one Doc at a time
    return tagged, events, idx


def _tag_chunked(ex, text, spans, context):
    """Whole-document tag_document() output assembled from context-padded chunk parses."""
    from gs_core_stage1 import SchemaEventExtractor
    cuts = [0] + paragraph_cuts(text) + [len(text)]
    tagged, idx, sid = [], [], 0
    for a, b in spans:
        a2 = max([c for c in cuts if c <= a - context], default=0)
        b2 = min([c for c in cuts if c >= b + context], default=len(text))
        doc = ex.tagger.nlp(text[a2:b2])
        for tok in doc:
            k = a2 + tok.idx
            if not a <= k < b:
                continue
            sid += bool(tok.is_sent_start)        # doc.sents is built from these flags
            if tok.is_space:
                continue
            tagged.append((tok.text, tok.lemma_.lower().strip() or tok.text.lower(),
                           ex.tagger._map(tok.pos_), sid - 1))
            idx.append(k)
        del doc
    # the core's extract(), verbatim, over the stitched tags
    shim = type('Shim', (), {})()
    shim.tagger = type('T', (), {'tag_document': staticmethod(lambda _t: tagged)})()
    shim.SCHEMA_POS, shim.SCHEMA_STOPWORDS = ex.SCHEMA_POS, ex.SCHEMA_STOPWORDS
    events = SchemaEventExtractor.extract(shim, text)
    return tagged, events, idx


def _build(row, chunk_above=CHUNK_ABOVE, chunk_chars=CHUNK_CHARS, context=CHUNK_CONTEXT):
    ex = extractor()
    path = CORPUS / row.file
    raw = path.read_text(encoding='utf-8-sig', errors='ignore')
    if raw.lstrip() != raw:
        raise AssertionError(f'{row.doc_id}: leading whitespace would shift region offsets')
    text = end.read_text(path)
    spans = [(0, len(text))] if len(text) <= chunk_above else paragraph_chunks(text, chunk_chars)
    try:
        tagged, events, idx = (_tag_whole(ex, text) if len(spans) == 1 else
                               _tag_chunked(ex, text, spans, context))
    except AssertionError as err:
        raise AssertionError(f'{row.doc_id}: {err}') from None
    if len(idx) != len(tagged):
        raise AssertionError(f'{row.doc_id}: offsets and tags differ in length')
    cuts = [int(c) for c in row.region_chars.split('|')]
    region = np.searchsorted(np.array(cuts[1:]), np.array(idx), side='right')
    ev = [e['position'] for e in events]
    if ev != sorted(ev):
        raise AssertionError(f'{row.doc_id}: events not in token order')
    out = {'token_pos': np.array([p for _, _, p, _ in tagged], dtype=object),
           'surface': np.array([s for s, _, _, _ in tagged], dtype=object),
           'lemma': np.array([l for _, l, _, _ in tagged], dtype=object),
           'token_char': np.array(idx, dtype=np.int64),
           'sentence_of_token': np.array([s for _, _, _, s in tagged], dtype=np.int64),
           'event_positions': np.array(ev, dtype=np.int64),
           'event_lemmas': np.array([e['lemma'] for e in events], dtype=object),
           'event_pos': np.array([e['pos'] for e in events], dtype=object),
           'region_of_token': region.astype(np.int64)}
    if len(spans) > 1:
        out['chunk_chars'] = np.array([a for a, _ in spans], dtype=np.int64)
    return out


def _signature(row):
    h = hashlib.sha256((CORPUS / row.file).read_bytes()).hexdigest()
    return f'{h}|{row.region_chars}'


def tagged(row):
    """Per-document tagging, cached."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f'{row.doc_id}.npz'
    sig = _signature(row)
    if path.exists():
        with np.load(path, allow_pickle=True) as z:
            if str(z['signature']) == sig:
                return {k: z[k] for k in z.files if k != 'signature'}
    g = _build(row)
    np.savez_compressed(path, signature=np.array(sig), **g, allow_pickle=True)
    return g


def load(tag=None):
    out = {}
    for row in manifest(tag).itertuples():
        g = tagged(row)
        view = cs.DocView(name=row.doc_id, task=row.genre, generator=row.generator,
                          tokens=list(zip([str(s) for s in g['surface']],
                                          [str(p) for p in g['token_pos']])),
                          event_positions=[int(p) for p in g['event_positions']],
                          event_lemmas=[str(l) for l in g['event_lemmas']],
                          sentence_of_token=g['sentence_of_token'])
        reg = g['region_of_token']
        K = len(row.region_chars.split('|'))
        present = [k for k in range(K) if (reg == k).any()]
        bounds = [(int(np.flatnonzero(reg == k)[0]), int(np.flatnonzero(reg == k)[-1]) + 1)
                  for k in present]
        if sum(b - a for a, b in bounds) != view.T or any(
                bounds[i][1] != bounds[i + 1][0] for i in range(len(bounds) - 1)):
            raise AssertionError(f'{row.doc_id}: regions do not tile the document')
        labels = row.region_labels.split('|')
        out[row.doc_id] = {'row': row, 'view': view, 'region_of_token': reg, 'bounds': bounds,
                           'labels': [labels[k] for k in present], 'surface': g['surface'],
                           'lemma': g['lemma'], 'token_char': g['token_char'],
                           'event_pos': g['event_pos']}
    return out

"""PRF -- agreement between two IRs of the same report (LaTeX source = reference).

Prose words: lower-cased alphabetic tokens (>= 2 letters) of the text segments of the body blocks
(para, list_item, theorem_head, heading), math and code excluded; footnotes, captions, title and
references excluded on both sides.

  word_f1     bag-of-words F1 between the two prose word multisets
  seq_ratio   difflib ratio of the two word sequences (order agreement)
  inline / display / blocks ratios   test-route count / reference count
  math_slot_f1  F1 over (preceding word, following word) contexts of math segments: do math
              objects sit in the same places in the prose?
"""

import collections
import difflib
import re

BODY = ('para', 'list_item', 'theorem_head', 'heading')


def prose_words(blocks):
    out = []
    for b in blocks:
        if b['type'] not in BODY:
            continue
        for s in b['segments']:
            if s['k'] == 't':
                out += [w.lower() for w in re.findall(r'[A-Za-z]{2,}', s['v'])]
    return out


def math_slots(blocks):
    out = []
    for b in blocks:
        if b['type'] not in BODY:
            continue
        segs = b['segments']
        for i, s in enumerate(segs):
            if s['k'] != 'm':
                continue
            prev = next((re.findall(r'[A-Za-z]{2,}', x['v'])[-1:] for x in reversed(segs[:i])
                         if x['k'] == 't' and re.findall(r'[A-Za-z]{2,}', x['v'])), [''])
            nxt = next((re.findall(r'[A-Za-z]{2,}', x['v'])[:1] for x in segs[i + 1:]
                        if x['k'] == 't' and re.findall(r'[A-Za-z]{2,}', x['v'])), [''])
            out.append(((prev or [''])[0].lower(), (nxt or [''])[0].lower()))
    return out


def f1(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    inter = sum((ca & cb).values())
    p = inter / max(1, sum(cb.values()))
    r = inter / max(1, sum(ca.values()))
    return 2 * p * r / (p + r) if p + r else 0.0


def agreement(ref, test):
    wa, wb = prose_words(ref), prose_words(test)
    sm = difflib.SequenceMatcher(None, wa, wb, autojunk=False)
    cnt = lambda bl, mode: sum(1 for b in bl if b['type'] in BODY for s in b['segments']
                               if s['k'] == 'm' and s['mode'] == mode)
    return {'ref_words': len(wa), 'test_words': len(wb), 'word_f1': round(f1(wa, wb), 4),
            'seq_ratio': round(sm.ratio(), 4),
            'inline_ratio': round(cnt(test, 'inline') / max(1, cnt(ref, 'inline')), 3),
            'display_ratio': round(cnt(test, 'display') / max(1, cnt(ref, 'display')), 3),
            'math_slot_f1': round(f1(math_slots(ref), math_slots(test)), 4),
            'body_blocks_ratio': round(sum(b['type'] in BODY for b in test) /
                                       max(1, sum(b['type'] in BODY for b in ref)), 3)}

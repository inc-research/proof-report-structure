"""PRF -- IR -> the analysed text variants, region offsets and the math-object table.

Variants (side by side, like surfaceX1's min / prose):

  ph      title, headings, theorem heads, paragraphs, list items, display blocks.
          inline math -> PH['inline'], display math -> PH['display'], code -> PH['code']:
          two-letter tokens that the tagger reads as nouns (grammatical slot for H and S) but whose
          lemma is shorter than the schema-event floor of 3 characters, so they never enter M.
  prose   paragraphs only (plus list items that end a sentence); headings, theorem heads, title
          and stand-alone display blocks dropped; paragraphs where math objects outnumber prose
          words dropped; placeholders as in ph. A display equation INSIDE a sentence keeps
          its placeholder, so the sentence stays grammatical.
  spoken  blocks as in ph; math verbalised into English (prf_verbalize.py), so mathematical
          vocabulary ("sum", "integral", "sigma") enters the schema events and hence M and
          Multiple_M. Code -> PH['code'].

Excluded from every variant (kept in the IR): captions, footnotes, tables, code / Lean blocks,
references, and back-matter sections (AI disclosure, acknowledgements, funding, contributions,
data availability, competing interests). Citations and cross-references were already rendered by
the IR as "[1]" / "1".

render() returns the text, the region table (top-level sections; regions tile the text), and one
record per math object with its character span in that variant.
"""

import re

import prf_ir as ir
import prf_verbalize as pv

PH = {'inline': 'Xq', 'display': 'Dq', 'code': 'Cq'}       # chosen by prf_fixtures.placeholder_gate
VARIANTS = ('ph', 'prose', 'spoken')
BACK_MATTER = re.compile(r'^\s*(ai\s+disclosure|ai\s+use|use\s+of\s+ai|acknowledge?ments?|funding|'
                         r'author\s+contributions?|data\s+availability|competing\s+interests?|'
                         r'declarations?|conflicts?\s+of\s+interest|statement\s+on\s+ai)',
                         re.I)
DROP_TYPES = {'caption', 'footnote', 'table', 'code', 'lean', 'references'}
TERMINAL = re.compile(r'[.!?]["\'”’)\]]*\s*$')


def region_key(section):
    if not section:
        return ''
    if section[0] == 'Appendix':
        return 'Appendix: ' + section[1] if len(section) > 1 else 'Appendix'
    return section[0]


def math_share(b):
    """Math objects / (math objects + prose words): source-format free (a LaTeX payload is longer
    than its PDF rendering, so a character share would differ by route)."""
    m = sum(1 for s in b['segments'] if s['k'] == 'm')
    t = sum(len(re.findall(r'[A-Za-z]{2,}', s['v'])) for s in b['segments'] if s['k'] == 't')
    return m / (m + t) if m + t else 0.0


def keep(b, variant):
    if b['type'] in DROP_TYPES:
        return False
    if any(BACK_MATTER.match(s) for s in b['section'][:1] + b['section'][1:2]):
        return False
    if variant == 'prose':
        if b['type'] == 'para':
            return math_share(b) <= 0.5
        if b['type'] == 'list_item':
            return bool(TERMINAL.search(ir.text_of(b, math='x', code='x'))) and math_share(b) <= 0.5
        return False
    return True


def _join(parts):
    """Concatenate pieces, putting a space between a placeholder / verbal math and a word."""
    out = ''
    for p in parts:
        if not p:
            continue
        if out and not out[-1].isspace() and not p[0].isspace():
            if (out[-1].isalnum() and p[0].isalnum()) or p[0] in '([' and out[-1].isalnum():
                out += ' '
        out += p
    return out


def render(blocks, variant):
    """(text, regions [(start_char, label)], math [{'start','end','mode','src','v'}])."""
    if variant not in VARIANTS:
        raise ValueError(variant)
    paras, regions, math = [], [], []
    pos = 0
    last_key = None
    for b in blocks:
        if not keep(b, variant):
            continue
        pieces, local = [], []
        for s in b['segments']:
            if s['k'] == 't':
                pieces.append(s['v'])
                continue
            if s['k'] == 'c':
                rep = PH['code']
            elif variant == 'spoken':
                rep = pv.verbalize(s['v'], s.get('src', 'latex')) or PH[s['mode']]
            else:
                rep = PH[s['mode']]
            before = _join(pieces)
            pieces.append(rep)
            after = _join(pieces)
            if s['k'] == 'm':
                local.append({'start': len(after) - len(rep), 'end': len(after),
                              'mode': s['mode'], 'src': s.get('src', 'latex'), 'v': s['v']})
        text = re.sub(r'[ \t]+', ' ', _join(pieces)).strip()
        if not text:
            continue
        # offsets survive the whitespace squeeze only approximately: re-find each rendered token
        raw = _join(pieces)
        lead = len(raw) - len(raw.lstrip())
        if raw.strip() != text:
            local = _reoffset(raw, text, local)
        else:
            local = [{**m, 'start': m['start'] - lead, 'end': m['end'] - lead} for m in local]
        if b['type'] == 'display_math' and variant != 'spoken':
            text = text.rstrip('.') + '.'
        key = region_key(b['section'])
        if key != last_key:
            if not regions or key:
                regions.append((pos, key or 'Front matter'))
            last_key = key
        for m in local:
            math.append({**m, 'start': pos + m['start'], 'end': pos + m['end']})
        paras.append(text)
        pos += len(text) + 2
    full = '\n\n'.join(paras)
    # regions: merge empty labels, force the first to start at 0, drop zero-length regions
    if regions:
        regions[0] = (0, regions[0][1])
    clean = []
    for start, label in regions:
        if clean and start == clean[-1][0]:
            clean[-1] = (start, label)
        elif clean and label == clean[-1][1]:
            continue
        else:
            clean.append((start, label))
    return full, clean, math


def _reoffset(raw, text, local):
    """Map span offsets from raw (before whitespace squeeze) to the squeezed text."""
    mapping, j = [], 0
    stripped = raw.lstrip()
    lead = len(raw) - len(stripped)
    k = 0
    for i, ch in enumerate(stripped):
        mapping.append(k)
        if ch in ' \t':
            if i + 1 < len(stripped) and stripped[i + 1] in ' \t':
                continue
        k += 1
    mapping.append(k)
    out = []
    for m in local:
        a = mapping[max(0, min(len(mapping) - 1, m['start'] - lead))]
        b = mapping[max(0, min(len(mapping) - 1, m['end'] - lead))]
        out.append({**m, 'start': a, 'end': b})
    return out

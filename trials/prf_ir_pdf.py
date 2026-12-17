"""PRF -- PDF -> IR (prf_ir.py), for TeX-produced PDFs (Computer Modern / Latin Modern fonts).

PyMuPDF span dictionaries (text, font, size, bbox) per line:

  math spans     font in a TeX math family (CMMI/CMSY/CMEX/CMBSY/MSAM/MSBM/EUFM/RSFS/LMMath*/
                 *Math*/STIX), or Unicode math characters
  ambiguous      roman-font spans that are digits, operators, brackets or a known function name
                 (log, max, ...); they join a math run only when adjacent to a math span, so
                 citation numbers "[40, 23]" stay text
  code           monospace fonts (CMTT / LMMono / *Mono* / Courier)
Layout:
  display lines  a line whose non-space characters are >= 60% math; consecutive display lines merge;
                 a trailing equation number "(3.4)" is dropped; the display stays inside its
                 paragraph as a 'display' segment (as in the LaTeX route)
  headings       a short line wholly in a bold face; a bold lead-in followed by text on the same
                 line is a run-in head; a bold lead-in that names a theorem kind is a theorem_head;
                 an italic "Proof." lead-in is a proof head. Section numbers are stripped.
  removed        page numbers, running heads/feet (text repeated on >= 30% of pages in the top or
                 bottom 7% band), footnotes (small type in the lower page), the title page's
                 author block; everything after a "References"/"Bibliography" heading
  repaired       ligatures (ﬁ ﬂ ...), end-of-line hyphenation (rejoined unless the hyphenated form
                 occurs elsewhere in the document)
"""

import collections
import re

import pymupdf

import prf_ir as ir
import prf_math as pm

MATH_FONT = re.compile(r'^(CMMI|CMSY|CMEX|CMBSY|CMMIB|MSAM|MSBM|EUFM|EUSM|EUEX|RSFS|LMMath|'
                       r'.*Math|STIX|Symbol|rsfs|txsy|txex|esint|wasy|stmary|bbm|dsrom)', re.I)
MONO_FONT = re.compile(r'(CMTT|LMMono|Mono|Courier|Inconsolata|Consolas|SFTT|cmtt)', re.I)
BOLD_FONT = re.compile(r'(CMBX|Bold|bx\d|CMB10|Semibold|Black|Heavy)', re.I)
ITAL_FONT = re.compile(r'(CMTI|CMSL|Italic|Oblique|ti\d)', re.I)
AMBIG = re.compile(r'^[\s\d.,;:()\[\]{}|+\-−=<>/*!′\'·×]*$|^\s*(' + '|'.join(sorted(pm.FUNCS))
                   + r')\s*$')
LIGS = {'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'ft', 'ﬆ': 'st'}
EQNUM = re.compile(r'\s*\((\d+(\.\d+)*[a-z]?|[A-Z]\.\d+)\)\s*$')
REF_HEAD = re.compile(r'^\s*(\d+\s+)?(references|bibliography|works cited)\s*$', re.I)
# the first line of a reference entry: "[12]", "[AGHP92]" or "A. B. Author, ..."
REF_ENTRY = re.compile(r'^\s*(\[(\d+|[A-Z][A-Za-z+\-]*\d{2}[a-z]?)\]|'
                       r'([A-Z][a-z]?\.\s*)+[A-Z][\w\u00C0-\u017F\'’\-]+,)')


def entries_follow(kept, idx, n=4, need=2):
    """True when at least `need` of the next n lines open a reference entry (a references
    heading placed early, e.g. before the appendices, or set small enough to read as a footnote)."""
    return sum(REF_ENTRY.match(text_of_spans(l['spans'])) is not None
               for l in kept[idx + 1:idx + 1 + n]) >= need
SEC_NUM = re.compile(r'^\s*((\d+|[A-Z])(\.\d+)*\.?)\s+(?=\S)')
KINDS = '|'.join(k.title() for k in ir.THEOREM_KINDS)
THM_HEAD = re.compile(rf'^\s*({KINDS})\b', re.I)


def lig(s):
    for a, b in LIGS.items():
        s = s.replace(a, b)
    return s


def span_kind(s):
    f, t = s['font'], s['text']
    if MONO_FONT.search(f):
        return 'C'
    if MATH_FONT.search(f) or any(c in pm.STRONG_CHARS for c in t):
        return 'M'
    if AMBIG.match(t):
        return 'A'
    return 'T'


def line_segments(spans):
    """Segments of one line: A spans join a math run only when touching an M span."""
    kinds = [span_kind(s) for s in spans]
    n = len(spans)
    in_math = [k == 'M' for k in kinds]
    for i in range(n):
        t = spans[i]['text']
        if kinds[i] == 'T' and t.strip() and ' ' not in t.strip() and len(t.strip()) <= 6:
            glued_l = i > 0 and kinds[i - 1] == 'M' and not t[0].isspace() and \
                not spans[i - 1]['text'][-1:].isspace()
            glued_r = i + 1 < n and kinds[i + 1] == 'M' and not t[-1].isspace() and \
                not spans[i + 1]['text'][:1].isspace()
            if glued_l or glued_r:
                in_math[i] = True
    changed = True
    while changed:
        changed = False
        for i in range(n):
            if kinds[i] == 'A' and not in_math[i]:
                left = i > 0 and in_math[i - 1]
                right = i + 1 < n and in_math[i + 1]
                if left or right:
                    # only bracket/space/digit glue; a lone comma or full stop after math is text
                    t = spans[i]['text']
                    if t.strip() in (',', '.', ';', ':', '', '],', '].', ']'):
                        if t.strip() == '' and left and right:
                            in_math[i] = True
                            changed = True
                        continue
                    in_math[i] = True
                    changed = True
    segs = []
    base_size = max((s['size'] for s in spans if s['text'].strip()), default=0)
    base_y = collections.Counter(round(s['origin'][1]) for s in spans
                                 if s['size'] >= 0.9 * base_size).most_common(1)
    base_y = base_y[0][0] if base_y else 0
    for s, k, m in zip(spans, kinds, in_math):
        t = lig(s['text'])
        if m and t.strip() and s['size'] < 0.85 * base_size:
            t = ('^' if (s['flags'] & 1 or s['origin'][1] < base_y - 0.5) else '_') + t.strip()
        if k == 'C' and not t.strip():
            segs.append({'k': 't', 'v': t})        # a monospace space is a space, not code
        elif k == 'C':
            if segs and segs[-1]['k'] == 'c':
                segs[-1]['v'] += t
            else:
                segs.append({'k': 'c', 'v': t})
        elif m:
            if segs and segs[-1]['k'] == 'm':
                segs[-1]['v'] += t
            else:
                segs.append({'k': 'm', 'v': t, 'mode': 'inline', 'src': 'unicode'})
        else:
            segs.append({'k': 't', 'v': t})
    # a math run's outer spaces belong to the text
    out = []
    for sg in segs:
        if sg['k'] == 'c':
            v = sg['v']
            lead, trail = v[:len(v) - len(v.lstrip())], v[len(v.rstrip()):]
            if lead:
                out.append({'k': 't', 'v': lead})
            out.append({**sg, 'v': v.strip()})
            if trail:
                out.append({'k': 't', 'v': trail})
        elif sg['k'] == 'm':
            v = sg['v']
            lead, trail = v[:len(v) - len(v.lstrip())], v[len(v.rstrip()):]
            if lead:
                out.append({'k': 't', 'v': lead})
            core = v.strip()
            mp = re.search(r'\s*([.,;:]+)$', core)
            if mp and not core.endswith('. . .'):
                core = core[:mp.start()]
                trail = mp.group(1) + trail
            if core:
                out.append({**sg, 'v': core})
            if trail:
                out.append({'k': 't', 'v': trail})
        else:
            out.append(sg)
    return out, kinds


def is_code_line(spans, kinds):
    """A listing line: monospace carries most of its characters and no roman word appears
    (Lean listings set symbols such as ≥ ∀ → in a math or symbol font between mono spans)."""
    if any(re.search('[\ufe00-\ufe0f]', sp['text']) for sp in spans):
        return False                       # an extensible delimiter: a displayed formula
    n = {'C': 0, 'other': 0}
    for sp, k in zip(spans, kinds):
        c = len(re.sub(r'\s', '', sp['text']))
        n['C' if k == 'C' else 'other'] += c
        if k == 'T' and re.search(r'[A-Za-z]{2,}', sp['text']):
            return False
    return n['C'] > 0 and n['C'] >= 0.6 * (n['C'] + n['other'])


def math_share(segs):
    m = sum(len(s['v'].strip()) for s in segs if s['k'] == 'm')
    t = sum(len(re.sub(r'\s', '', s['v'])) for s in segs)
    return m / t if t else 0.0


def page_lines(doc):
    """[(page, y0, y1, x0, x1, spans, size, block_id)] for every text line."""
    out = []
    for pno, page in enumerate(doc):
        d = page.get_text('dict', flags=pymupdf.TEXT_PRESERVE_LIGATURES * 0)
        for bi, b in enumerate(d['blocks']):
            for l in b.get('lines', []):
                spans = [s for s in l['spans'] if s['text']]
                if not spans or not ''.join(s['text'] for s in spans).strip():
                    continue
                size = max(s['size'] for s in spans if s['text'].strip()) \
                    if any(s['text'].strip() for s in spans) else spans[0]['size']
                x0, y0, x1, y1 = l['bbox']
                out.append({'page': pno, 'y0': y0, 'y1': y1, 'x0': x0, 'x1': x1, 'spans': spans,
                            'size': size, 'block': (pno, bi), 'h': page.rect.height,
                            'w': page.rect.width})
    return out


def figure_clusters(page, pad=6):
    """Bounding boxes of clustered vector drawings (figures); thin rules alone do not count."""
    rects = [pymupdf.Rect(d['rect']) for d in page.get_drawings()]
    clusters = []
    for r in rects:
        r = pymupdf.Rect(r.x0 - pad, r.y0 - pad, r.x1 + pad, r.y1 + pad)
        merged = True
        while merged:
            merged = False
            for c in clusters:
                if c.intersects(r):
                    clusters.remove(c)
                    r = r | c
                    merged = True
                    break
        clusters.append(r)
    return [c for c in clusters if c.width > 80 and c.height > 40]


def text_of_spans(spans):
    return lig(''.join(s['text'] for s in spans))


def convert(path):
    doc = pymupdf.open(path)
    lines = page_lines(doc)
    n_pages = len(doc)
    chars_by_size = collections.Counter()
    for l in lines:
        for s in l['spans']:
            chars_by_size[round(s['size'])] += len(s['text'].strip())
    body = chars_by_size.most_common(1)[0][0]

    # running heads / feet and page numbers
    band = collections.Counter()
    for l in lines:
        if l['y0'] < 0.07 * l['h'] or l['y1'] > 0.93 * l['h']:
            band[re.sub(r'\d+', '#', text_of_spans(l['spans']).strip())] += 1
    furniture = {k for k, v in band.items() if v >= max(3, 0.3 * n_pages)}

    kept = []
    for l in lines:
        t = text_of_spans(l['spans']).strip()
        edge = l['y0'] < 0.07 * l['h'] or l['y1'] > 0.93 * l['h']
        if edge and (re.fullmatch(r'\d+', t) or re.sub(r'\d+', '#', t) in furniture):
            continue
        l['footnote'] = l['size'] < 0.85 * body and l['y0'] > 0.6 * l['h'] and \
            not any(MATH_FONT.search(s['font']) for s in l['spans'][:1])
        kept.append(l)

    left = collections.Counter(round(l['x0']) for l in kept).most_common(1)[0][0]
    right = collections.Counter(round(l['x1']) for l in kept
                                if l['x1'] > l['w'] * 0.6).most_common(1)[0][0]
    figure_rects = {pno: figure_clusters(page) for pno, page in enumerate(doc)}
    for l in kept:
        bb = pymupdf.Rect(l['x0'], l['y0'], l['x1'], l['y1'])
        l['figure'] = any(r.contains(bb) for r in figure_rects[l['page']]) and \
            len(text_of_spans(l['spans']).split()) <= 8

    # hyphenated forms present in the document (to decide joins)
    alltext = ' '.join(text_of_spans(l['spans']) for l in kept)
    hyph_forms = set(re.findall(r'\b\w+-\w+\b', alltext))

    blocks, cur, section, refs = [], None, [], False
    prev_block_id = None
    title_done = False
    first_page_top = [l for l in kept if l['page'] == 0]
    max_size = max((l['size'] for l in first_page_top), default=body)

    pending = []

    def flush():
        nonlocal cur
        if cur and cur['segments']:
            blocks.append(cur)
        cur = None
        blocks.extend(pending)
        pending.clear()

    for idx, l in enumerate(kept):
        spans = l['spans']
        t = text_of_spans(spans).strip()
        if refs:
            is_head = all(BOLD_FONT.search(sp['font']) for sp in spans if sp['text'].strip()) \
                and len(t.split()) <= 14 and l['size'] >= body - 0.5 and \
                (re.match(r'^\s*([A-Z](\.\d+)*\.?(\s+\S.*)?|appendix\b.*)$', t) is not None or
                 re.match(r'^\s*appendix', t, re.I) is not None) and l['size'] > body + 1
            # an "Appendix ..." line at body size closes the list in any face (small caps)
            is_head = is_head or (re.match(r'^\s*appendix\b', t, re.I) is not None and
                                  len(t.split()) <= 14 and l['size'] >= body - 0.5)
            if not is_head:
                blocks[-1]['segments'][0]['v'] += '\n' + t
                continue
            refs = False
            section = ['Appendix']
        if REF_HEAD.match(t) and entries_follow(kept, idx):
            flush()
            blocks.append(ir.block('references', [{'k': 't', 'v': ''}], section))
            refs = True
            continue
        if l['footnote'] or l.get('figure'):
            if l['footnote']:
                pending.append(ir.block('footnote', [{'k': 't', 'v': t}], section))
            continue
        # title: the largest type on page 1
        if not title_done and l['page'] == 0 and l['size'] >= max_size - 0.5 and \
                l['size'] > body * 1.2:
            if blocks and blocks[-1]['type'] == 'title':
                blocks[-1]['segments'][0]['v'] += ' ' + t
            else:
                flush()
                blocks.append(ir.block('title', [{'k': 't', 'v': t}]))
            continue
        if blocks and blocks[-1]['type'] == 'title' and not title_done:
            if re.match(r'^\s*abstract\b', t, re.I):
                title_done = True
            elif l['page'] == 0:
                continue          # author / affiliation / date block
            else:
                title_done = True
        bold_lead = [s for s in spans if s['text'].strip()][:1]
        all_bold = all(BOLD_FONT.search(s['font']) for s in spans if s['text'].strip())
        new_block = l['block'] != prev_block_id
        prev_block_id = l['block']
        # a references heading in any face (bold, small caps, plain)
        if REF_HEAD.match(t) and l['size'] >= body - 0.6 and l['page'] >= 0.4 * n_pages:
            flush()
            blocks.append(ir.block('references', [{'k': 't', 'v': ''}], section))
            refs = True
            continue
        # headings
        if all_bold and len(t.split()) <= 14 and not re.search(r'[.:]$', t) or \
                (all_bold and re.match(r'^\s*abstract\.?\s*$', t, re.I)):
            flush()
            title = SEC_NUM.sub('', t).strip().rstrip('.')
            if REF_HEAD.match(t):
                blocks.append(ir.block('references', [{'k': 't', 'v': ''}], section))
                refs = True
                continue
            if title.lower() == 'abstract':
                section = ['Abstract']
            else:
                level = SEC_NUM.match(t).group(1).count('.') if SEC_NUM.match(t) else 0
                prefix = ['Appendix'] if section[:1] == ['Appendix'] else []
                if title.lower().startswith('appendix'):
                    section = ['Appendix']
                else:
                    section = prefix + section[len(prefix):len(prefix) + level] + [title]
            blocks.append(ir.block('heading', [{'k': 't', 'v': title}], section))
            continue
        segs, kinds = line_segments(spans)
        # run-in bold head / theorem head / proof head at the start of a block
        if new_block and bold_lead and BOLD_FONT.search(bold_lead[0]['font']):
            k = 0
            while k < len(spans) and (BOLD_FONT.search(spans[k]['font']) or not spans[k]['text'].strip()):
                k += 1
            head = text_of_spans(spans[:k]).strip()
            if head and k < len(spans):
                flush()
                m = THM_HEAD.match(head)
                kind = m.group(1).lower() if m else ''
                blocks.append(ir.block('theorem_head' if m else 'heading',
                                       [{'k': 't', 'v': SEC_NUM.sub('', head)}], section,
                                       label=kind or 'runin'))
                segs, kinds = line_segments(spans[k:])
        elif new_block and spans and ITAL_FONT.search(spans[0]['font']) and \
                re.match(r'^\s*Proof\b', spans[0]['text']):
            flush()
            m = re.match(r'^\s*(Proof[^.]*\.)\s*', t)
            blocks.append(ir.block('theorem_head', [{'k': 't', 'v': m.group(1) if m else 'Proof.'}],
                                   section, label='proof'))
            head_len = len(m.group(0)) if m else 0
            rest = []
            consumed = 0
            for s in spans:
                if consumed + len(s['text']) <= head_len:
                    consumed += len(s['text'])
                    continue
                rest.append(s)
            segs, kinds = line_segments(rest)
        if new_block and re.match(r'^\s*([•∙◦▪–]|\((\d+|[ivx]+|[a-z])\))\s', t):
            flush()
            cur = ir.block('list_item', [], section, label=t.split()[0])
            cur['segments'] += segs
            continue
        if re.match(r'^\s*(Figure|Fig\.|Table)\s+\d', t):
            flush()
            blocks.append(ir.block('caption', segs, section))
            continue
        n_mono = sum(len(re.sub(r'\s', '', sp['text'])) for sp, k in zip(l['spans'], kinds)
                     if k == 'C')
        if is_code_line(l['spans'], kinds) and (
                n_mono >= 12 or (blocks and blocks[-1]['type'] in ('code', 'lean') and cur is None)
                or all(k == 'C' for k in kinds if k)):
            # a short mono fragment alone on a line is wrapped inline code unless it continues
            # a listing (or the line is all mono, the old rule)
            flush()
            if blocks and blocks[-1]['type'] in ('code', 'lean'):
                blocks[-1]['segments'][0]['v'] += '\n' + t
            else:
                blocks.append(ir.block('code', [{'k': 'c', 'v': t}], section))
            continue
        indented = l['x0'] > left + 18 and l['x1'] < right - 5
        centred = abs((l['x0'] + l['x1']) / 2 - (left + right) / 2) < 0.18 * (right - left)
        prose_run = max((len(re.findall(r'[A-Za-z]{2,}', sg['v'])) for sg in segs
                         if sg['k'] == 't'), default=0)
        display = math_share(segs) >= 0.8 and prose_run < 3 and (indented or centred) and \
            not (l['x0'] <= left + 18 and len(t) > 0.8 * (right - left) / 5)
        if display:
            v = EQNUM.sub('', ''.join(s['v'] for s in segs)).strip()
            tail = ''
            mm = re.search(r'\s*([.,;])$', v)
            if mm:
                tail, v = mm.group(1), v[:mm.start()]
            if cur is None:
                cur = ir.block('para', [], section)
            if cur['segments'] and cur['segments'][-1].get('mode') == 'display' and \
                    not cur['segments'][-1].get('closed'):
                cur['segments'][-1]['v'] += ' ' + v
            else:
                cur['segments'].append({'k': 't', 'v': ' '})
                cur['segments'].append({'k': 'm', 'v': v, 'mode': 'display', 'src': 'unicode'})
            if tail:
                cur['segments'][-1]['closed'] = True
                cur['segments'].append({'k': 't', 'v': tail + ' '})
            continue
        # running text: a new PyMuPDF block starts a new paragraph unless the last one is mid-sentence
        # after a display
        if new_block and cur is not None:
            last_txt = ir.text_of(cur, math='x', code='x').rstrip()
            ends_display = cur['segments'] and cur['segments'][-1].get('mode') == 'display'
            starts_lower = bool(re.match(r'^\s*[a-z]', t))
            if not (ends_display and starts_lower) and not (not re.search(r'[.!?:]$', last_txt)
                                                            and starts_lower):
                flush()
        if cur is None:
            cur = ir.block('para', [], section)
        # join with dehyphenation
        if cur['segments']:
            lastseg = cur['segments'][-1]
            if lastseg['k'] == 't' and lastseg['v'].endswith('-') and segs and segs[0]['k'] == 't':
                w1 = re.search(r'(\w+)-$', lastseg['v'])
                w2 = re.match(r'(\w+)', segs[0]['v'])
                if w1 and w2 and f'{w1.group(1)}-{w2.group(1)}' not in hyph_forms:
                    lastseg['v'] = lastseg['v'][:-1]
                    cur['segments'] += segs
                    continue
                cur['segments'] += segs
                continue
            cur['segments'].append({'k': 't', 'v': ' '})
        cur['segments'] += segs
    flush()
    merged = []
    for b in blocks:
        if merged and merged[-1]['type'] == 'heading' and b['type'] == 'heading' and \
                re.fullmatch(r'[\dA-Z](\.\d+)*\.?', ir.text_of(merged[-1]).strip()):
            merged[-1] = {**b, 'section': b['section']}
            continue
        merged.append(b)
    blocks = merged
    for b in blocks:
        for s in b['segments']:
            s.pop('closed', None)
        if b['type'] == 'title' and b['segments']:
            b['segments'][-1]['v'] = re.sub(r'[∗*†‡§]+\s*$', '', b['segments'][-1]['v'])
    blocks = ir.tidy(blocks)
    meta = {'source_format': 'pdf', 'main': str(path), 'pages': n_pages, 'body_size': body,
            'furniture_patterns': len(furniture)}
    return meta, blocks


def convert_p4l(path):
    """The pymupdf4llm route for comparison: PDF -> Markdown -> prf_ir_md."""
    import pymupdf4llm
    import prf_ir_md
    md = pymupdf4llm.to_markdown(str(path), show_progress=False)
    return {'source_format': 'pdf-pymupdf4llm', 'main': str(path)}, prf_ir_md.convert_text(md)

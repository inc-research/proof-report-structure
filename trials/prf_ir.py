"""PRF -- the intermediate representation (IR) shared by every source format.

A report becomes an ordered list of BLOCKS:

    {'type': one of BLOCK_TYPES,
     'segments': [{'k': 't', 'v': text}
                  | {'k': 'm', 'v': payload, 'mode': 'inline' | 'display', 'src': 'latex' | 'unicode'}
                  | {'k': 'c', 'v': code}],              # inline code / URLs
     'section': [top-level title, sub-title, ...],      # 'Appendix' prefixed after \\appendix
     'label': theorem kind or list marker (optional)}

Display math that sits INSIDE a sentence (the usual LaTeX case: "the relaxation is \\[ ... \\]. In
particular ...") stays a segment of its paragraph, mode 'display', so rendering never breaks the
sentence around it. A display block standing alone between paragraphs is a 'display_math' block.

The IR is format-free: prf_render.py turns it into the analysed variants, so LaTeX, Markdown and
PDF sources are rendered by the same code. READ-ONLY with respect to takeX/.
"""

import json
import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
CORPUS = ROOT / 'prove' / 'corpus_proofs'
RAW = CORPUS / 'raw'
IR_DIR = CORPUS / 'ir'

BLOCK_TYPES = ('title', 'heading', 'para', 'display_math', 'theorem_head', 'list_item', 'code',
               'lean', 'table', 'caption', 'footnote', 'references')

THEOREM_KINDS = ('theorem', 'lemma', 'proposition', 'corollary', 'definition', 'remark',
                 'example', 'conjecture', 'claim', 'fact', 'observation', 'problem', 'question',
                 'assumption', 'notation', 'hypothesis', 'construction', 'exercise', 'proof',
                 'step', 'case', 'condition', 'property', 'principle', 'algorithm')


def block(btype, segments=None, section=(), label=''):
    if btype not in BLOCK_TYPES:
        raise ValueError(btype)
    return {'type': btype, 'segments': list(segments or []), 'section': list(section),
            'label': label}


def text_of(b, math='', code=''):
    """Plain text of a block with math / code segments replaced by fixed strings."""
    out = []
    for s in b['segments']:
        out.append(s['v'] if s['k'] == 't' else (math if s['k'] == 'm' else code))
    return ''.join(out)


def tidy(blocks):
    """Merge adjacent text segments, collapse whitespace inside paragraphs, drop empty blocks."""
    out = []
    for b in blocks:
        segs = []
        for s in b['segments']:
            if s['k'] == 't':
                v = re.sub(r'\s+', ' ', s['v'])
                if segs and segs[-1]['k'] == 't':
                    segs[-1]['v'] += v
                else:
                    segs.append({'k': 't', 'v': v})
            elif s['v'].strip():
                segs.append(s)
        if segs and segs[0]['k'] == 't':
            segs[0]['v'] = segs[0]['v'].lstrip()
            if not segs[0]['v']:
                segs.pop(0)
        if segs and segs[-1]['k'] == 't':
            segs[-1]['v'] = segs[-1]['v'].rstrip()
            if not segs[-1]['v']:
                segs.pop()
        if segs or b['type'] == 'references':
            out.append({**b, 'segments': segs})
    return out


def counts(blocks):
    c = {'blocks': len(blocks), 'inline': 0, 'display': 0, 'math_chars': 0, 'text_chars': 0,
         'code': 0}
    for b in blocks:
        for s in b['segments']:
            if s['k'] == 'm':
                c['display' if s['mode'] == 'display' else 'inline'] += 1
                c['math_chars'] += len(s['v'])
            elif s['k'] == 't':
                c['text_chars'] += len(s['v'])
            else:
                c['code'] += 1
        for t in BLOCK_TYPES:
            pass
    c['by_type'] = {}
    for b in blocks:
        c['by_type'][b['type']] = c['by_type'].get(b['type'], 0) + 1
    return c


def save(report_id, meta, blocks, suffix=''):
    IR_DIR.mkdir(parents=True, exist_ok=True)
    path = IR_DIR / f'{report_id}{suffix}.json'
    path.write_text(json.dumps({'report_id': report_id, 'meta': meta, 'counts': counts(blocks),
                                'blocks': blocks}, ensure_ascii=False, indent=0),
                    encoding='utf-8')
    return path


def load(report_id, suffix=''):
    return json.loads((IR_DIR / f'{report_id}{suffix}.json').read_text(encoding='utf-8'))

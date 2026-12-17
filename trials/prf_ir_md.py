"""PRF -- Markdown -> IR (prf_ir.py).

markdown-it (CommonMark + tables) with the dollarmath plugin:
  $..$ / $$..$$, GitHub's $`..`$ and ```math fences  -> math segments (src 'latex')
  plain-text Unicode / ASCII math in prose (y² + xy = x³, p ≥ 5)  -> math segments (src 'unicode',
                                                                   prf_math.detect_runs)
  `code` spans                                         -> code segments (Lean names, paths)
  ```lean fences -> lean blocks;  other fences -> code;  tables -> table;  list items -> list_item
  a paragraph opening with a bold run-in head ("**2. Frey package.** ...") -> heading (label
  'runin') + the rest of the paragraph
  inline HTML: <sup>x</sup> -> ^(x), <sub>x</sub> -> _(x), other tags dropped
A $$ block between paragraphs joins the previous paragraph when that paragraph does not end a
sentence (it is then part of the sentence), else it stands alone as display_math.
"""

import re

from markdown_it import MarkdownIt
from mdit_py_plugins.dollarmath import dollarmath_plugin

import prf_ir as ir
import prf_math as pm

MD = MarkdownIt('commonmark').enable('table').use(dollarmath_plugin, allow_space=True,
                                                   double_inline=True)


def _html(s):
    s = re.sub(r'<sup>(.*?)</sup>', r'^(\1)', s, flags=re.S)
    s = re.sub(r'<sub>(.*?)</sub>', r'_(\1)', s, flags=re.S)
    return re.sub(r'<[^>]+>', '', s)


def inline_segments(tok):
    """Segments of one markdown-it 'inline' token."""
    segs, bold, open_at_start, runin = [], 0, False, None

    def empty():
        return not any(x['v'].strip() for x in segs)
    for c in tok.children or []:
        t = c.type
        if t == 'text':
            segs += pm.detect_runs(c.content)
        elif t == 'math_inline' or t == 'math_inline_double':
            segs.append({'k': 'm', 'v': c.content, 'mode': 'inline', 'src': 'latex'})
        elif t == 'code_inline':
            segs.append({'k': 'c', 'v': c.content})
        elif t in ('softbreak', 'hardbreak'):
            segs.append({'k': 't', 'v': ' '})
        elif t == 'html_inline':
            v = _html(c.content)
            if v:
                segs.append({'k': 't', 'v': v})
        elif t == 'strong_open':
            if bold == 0 and empty() and runin is None:
                open_at_start = True
            bold += 1
        elif t == 'strong_close':
            bold -= 1
            if bold == 0 and open_at_start and runin is None:
                runin = len(segs)
                open_at_start = False
    if runin is not None and runin >= len(segs):
        runin = None                       # the whole paragraph is bold: not a run-in head
    return segs, runin


def _ends_sentence(b):
    t = ir.text_of(b, math='x', code='x').rstrip()
    return bool(re.search(r'[.!?]["\')\]]*$', t))


def convert_text(text):
    text = re.sub(r'\$`([^`]+)`\$', r'$\1$', text)            # GitHub inline math
    tokens = MD.parse(text)
    blocks, section, in_item, i = [], [], 0, 0
    while i < len(tokens):
        t = tokens[i]
        if t.type == 'heading_open':
            level = int(t.tag[1])
            segs, _ = inline_segments(tokens[i + 1])
            title = ir.text_of({'segments': segs}, math='', code='').strip()
            section = section[:max(0, level - 2)] + [title] if level > 1 else [title]
            blocks.append(ir.block('title' if level == 1 and not blocks else 'heading', segs,
                                   section, label=t.tag))
            i += 3
            continue
        if t.type in ('list_item_open',):
            in_item += 1
        elif t.type == 'list_item_close':
            in_item -= 1
        elif t.type == 'paragraph_open':
            segs, runin = inline_segments(tokens[i + 1])
            if runin and not in_item:
                head, rest = segs[:runin], segs[runin:]
                blocks.append(ir.block('heading', head, section, label='runin'))
                segs = rest
            if segs:
                blocks.append(ir.block('list_item' if in_item else 'para', segs, section,
                                       label='•' if in_item else ''))
            i += 3
            continue
        elif t.type == 'math_block' or (t.type == 'fence' and t.info.strip() == 'math'):
            seg = {'k': 'm', 'v': t.content.strip(), 'mode': 'display', 'src': 'latex'}
            if blocks and blocks[-1]['type'] in ('para', 'list_item') and \
                    not _ends_sentence(blocks[-1]):
                blocks[-1]['segments'].append({'k': 't', 'v': ' '})
                blocks[-1]['segments'].append(seg)
            else:
                blocks.append(ir.block('display_math', [seg], section))
        elif t.type in ('fence', 'code_block'):
            lang = (t.info or '').strip().split()[:1]
            kind = 'lean' if lang and lang[0].lower() == 'lean' else 'code'
            blocks.append(ir.block(kind, [{'k': 'c', 'v': t.content}], section,
                                   label=lang[0] if lang else ''))
        elif t.type == 'table_open':
            j = i
            cells = []
            while tokens[j].type != 'table_close':
                if tokens[j].type == 'inline':
                    cells.append(tokens[j].content)
                j += 1
            blocks.append(ir.block('table', [{'k': 't', 'v': ' | '.join(cells)}], section))
            i = j + 1
            continue
        elif t.type == 'html_block':
            v = _html(t.content).strip()
            if v:
                blocks.append(ir.block('para', pm.detect_runs(v), section))
        i += 1
    return ir.tidy(blocks)


def convert(path):
    text = path.read_text(encoding='utf-8', errors='replace')
    blocks = convert_text(text)
    return {'source_format': 'markdown', 'main': str(path)}, blocks

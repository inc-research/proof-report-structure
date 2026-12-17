"""PRF -- math tokenisation, plain-text math detection, and the math channel.

1. latex_tokens(latex)  / unicode_tokens(text): a math object -> [(surface, class)]. The class
   alphabet MATH_SYMBOLS has 10 symbols; delimiters and separators get 'PUNCT', so the core's
   token_role makes them spacers, exactly as punctuation is in the NL channel.
2. detect_runs(text): plain text (Markdown, PDF) -> IR segments, cutting out runs of Unicode /
   ASCII math ("a^p + b^p = c^p", "p ≥ 5", "Γ₀(2)", a lone variable "p").
3. math_view(objects): the math objects of a document, in order, as a chaos_series.DocView whose
   tokens are (surface, class), whose events are the named objects (IDENT / SET / FUNC tokens,
   normalised), and whose "sentences" are the math objects. The core's compute_series then runs
   on it unchanged with symbols=MATH_SYMBOLS (the alphabet override the core already supports).
"""

import re
import unicodedata

import numpy as np

MATH_SYMBOLS = ('IDENT', 'NUM', 'OP', 'REL', 'FUNC', 'BIGOP', 'STRUCT', 'SET', 'TEXT', 'OTHER')
EVENT_CLASSES = ('IDENT', 'SET', 'FUNC')

GREEK = {'alpha', 'beta', 'gamma', 'delta', 'epsilon', 'varepsilon', 'zeta', 'eta', 'theta',
         'vartheta', 'iota', 'kappa', 'lambda', 'mu', 'nu', 'xi', 'pi', 'varpi', 'rho', 'varrho',
         'sigma', 'varsigma', 'tau', 'upsilon', 'phi', 'varphi', 'chi', 'psi', 'omega', 'Gamma',
         'Delta', 'Theta', 'Lambda', 'Xi', 'Pi', 'Sigma', 'Upsilon', 'Phi', 'Psi', 'Omega',
         'ell', 'hbar', 'aleph', 'beth', 'imath', 'jmath', 'partial', 'nabla', 'emptyset',
         'varnothing', 'infty'}
FUNCS = {'log', 'ln', 'lg', 'exp', 'sin', 'cos', 'tan', 'cot', 'sec', 'csc', 'sinh', 'cosh',
         'tanh', 'arcsin', 'arccos', 'arctan', 'max', 'min', 'sup', 'inf', 'lim', 'limsup',
         'liminf', 'det', 'dim', 'ker', 'deg', 'gcd', 'lcm', 'Pr', 'arg', 'hom', 'Hom', 'rank',
         'tr', 'Tr', 'mod', 'bmod', 'pmod', 'deg', 'span', 'supp', 'vol', 'Re', 'Im', 'sgn',
         'poly', 'polylog', 'Var', 'Cov', 'diam', 'dist', 'id', 'End', 'Aut', 'Gal', 'Spec'}
BIGOPS = {'sum', 'prod', 'coprod', 'int', 'iint', 'iiint', 'oint', 'bigcup', 'bigcap',
          'bigoplus', 'bigotimes', 'bigvee', 'bigwedge', 'bigsqcup', 'biguplus'}
RELS = {'le', 'leq', 'ge', 'geq', 'ne', 'neq', 'lt', 'gt', 'approx', 'sim', 'simeq', 'equiv',
        'cong', 'in', 'notin', 'ni', 'subset', 'subseteq', 'subsetneq', 'supset', 'supseteq',
        'to', 'mapsto', 'rightarrow', 'leftarrow', 'Rightarrow', 'Leftarrow', 'leftrightarrow',
        'Leftrightarrow', 'iff', 'implies', 'impliedby', 'longrightarrow', 'longmapsto', 'mid',
        'nmid', 'll', 'gg', 'propto', 'perp', 'models', 'vdash', 'prec', 'preceq', 'succ',
        'succeq', 'lesssim', 'gtrsim', 'asymp', 'coloneqq', 'eqqcolon', 'triangleq', 'leqslant',
        'geqslant', 'parallel', 'hookrightarrow', 'twoheadrightarrow', 'xrightarrow', 'divides',
        'sqsubseteq', 'trianglelefteq', 'lhd', 'unlhd'}
OPS = {'cdot', 'times', 'pm', 'mp', 'circ', 'otimes', 'oplus', 'wedge', 'vee', 'setminus', 'cup',
       'cap', 'div', 'ast', 'star', 'bullet', 'sqcup', 'uplus', 'odot', 'neg', 'lnot', 'land',
       'lor', 'forall', 'exists', 'nexists', 'prime', 'dagger', 'triangle', 'Box', 'diamond'}
STRUCTS = {'frac', 'dfrac', 'tfrac', 'cfrac', 'sqrt', 'binom', 'dbinom', 'tbinom', 'overline',
           'underline', 'hat', 'widehat', 'tilde', 'widetilde', 'bar', 'vec', 'dot', 'ddot',
           'overbrace', 'underbrace', 'stackrel', 'overset', 'underset', 'check', 'breve',
           'mathring', 'pmatrix', 'bmatrix'}
DELIMS = {'langle', 'rangle', 'lfloor', 'rfloor', 'lceil', 'rceil', 'lvert', 'rvert', 'lVert',
          'rVert', 'vert', 'Vert', '{', '}', '|', ',', ';', '!', ' ', ':', 'colon'}
SKIP = {'left', 'right', 'big', 'Big', 'bigg', 'Bigg', 'bigl', 'bigr', 'Bigl', 'Bigr', 'biggl',
        'biggr', 'quad', 'qquad', 'displaystyle', 'textstyle', 'scriptstyle', 'limits',
        'nolimits', 'notag', 'nonumber', 'label', 'tag', 'middle', 'phantom', 'hphantom',
        'vphantom', 'mathstrut', 'strut', 'allowbreak', 'nobreak', 'hspace', 'vspace',
        'begin', 'end', 'qedhere', 'boxed', 'lefteqn'}
FONT = {'mathcal', 'mathscr', 'mathfrak', 'mathbf', 'mathsf', 'mathit', 'boldsymbol', 'bm',
        'mathbb', 'mathbbm', 'mathds', 'mathtt', 'mathnormal', 'pmb', 'bf', 'cal', 'rm', 'it'}
NAMED = {'operatorname', 'mathrm', 'operatorname*'}
TEXTS = {'text', 'textrm', 'mbox', 'textup', 'textit', 'textbf', 'textsf', 'texttt', 'hbox',
         'textnormal', 'emph'}
DOTS = {'ldots', 'cdots', 'dots', 'vdots', 'ddots', 'dotsc', 'dotsb', 'dotsm'}

_TOK = re.compile(r'\\[A-Za-z]+\*?|\\[^A-Za-z]|[A-Za-z]|\d+(?:\.\d+)?|\s+|.', re.S)


def _group(s, i):
    """(content, end) of a brace group at s[i] (skipping spaces), else the next single token."""
    while i < len(s) and s[i].isspace():
        i += 1
    if i < len(s) and s[i] == '{':
        depth = 0
        for j in range(i, len(s)):
            if s[j] == '{' and (j == 0 or s[j - 1] != '\\'):
                depth += 1
            elif s[j] == '}' and s[j - 1] != '\\':
                depth -= 1
                if depth == 0:
                    return s[i + 1:j], j + 1
        return s[i + 1:], len(s)
    m = _TOK.match(s, i)
    return (m.group(0), m.end()) if m else ('', i)


def latex_tokens(latex):
    """[(surface, class)] for one LaTeX math payload. Grouping braces are not tokens."""
    out, i, s = [], 0, latex
    while i < len(s):
        m = _TOK.match(s, i)
        t = m.group(0)
        i = m.end()
        if t.isspace() or t in ('{', '}', '&', '~'):
            continue
        if t.startswith('\\'):
            name = t[1:].rstrip('*') if t[1:2].isalpha() else t[1:]
            if name in FONT:
                g, i = _group(s, i)
                body = re.sub(r'[{}\s]', '', g)
                cls = 'SET' if name in ('mathbb', 'mathbbm', 'mathds') else 'IDENT'
                out.append((f'\\{name}{{{body}}}', cls))
            elif name in NAMED:
                g, i = _group(s, i)
                body = re.sub(r'[{}\\\s]', '', g)
                out.append((body, 'FUNC' if len(body) > 1 else 'IDENT'))
            elif name in TEXTS:
                g, i = _group(s, i)
                out.append((g.strip(), 'TEXT'))
            elif name in GREEK:
                out.append((t, 'NUM' if name == 'infty' else 'IDENT'))
            elif name in FUNCS:
                out.append((name, 'FUNC'))
            elif name in BIGOPS:
                out.append((name, 'BIGOP'))
            elif name in RELS:
                out.append((t, 'REL'))
            elif name in OPS:
                out.append((t, 'OP'))
            elif name in STRUCTS:
                out.append((t, 'STRUCT'))
            elif name in DELIMS:
                out.append((t, 'PUNCT'))
            elif name in DOTS:
                out.append(('...', 'OTHER'))
            elif name in SKIP or name == '\\':
                if name in ('begin', 'end', 'label', 'tag', 'hspace', 'vspace', 'phantom',
                            'hphantom', 'vphantom'):
                    _, i = _group(s, i)
                continue
            else:
                out.append((t, 'OTHER'))
        elif t.isalpha():
            out.append((t, 'IDENT'))
        elif t[0].isdigit():
            out.append((t, 'NUM'))
        elif t in '^_':
            out.append((t, 'STRUCT'))
        elif t in '+-*/!\'':
            out.append((t, 'OP'))
        elif t in '=<>':
            out.append((t, 'REL'))
        elif t in '()[]|,;.:':
            out.append((t, 'REL' if t == ':' else 'PUNCT'))
        else:
            out.append((t, 'OTHER'))
    return out


# ---------------------------------------------------------------- Unicode / ASCII math

SUP = dict(zip('⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾ⁿⁱᵏʲ', '0123456789+-=()nikj'))
SUB = dict(zip('₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎ₐₑₒₓₙₖₘₚₛₜᵢⱼ', '0123456789+-=()aeoxnkmpstij'))
U_SET = set('ℝℕℤℚℂℙ𝔽ℍ𝔸𝔼')
U_REL = set('=<>≤≥≠≈∼≃≡≅∈∉∋⊂⊆⊊⊃⊇→↦←⇒⇐⇔↔≪≫∝⊥⊨⊢≺≼≻≽≲≳≍≔∣∤⟶↪↠⊴◁')
U_OP = set('+−-*/·×±∓∘⊗⊕∧∨∖∪∩÷∗⋆•⊔⊎⊙¬∀∃∄′″†!')
U_BIG = set('∑∏∐∫∬∭∮⋃⋂⨁⨂⋁⋀')
U_STRUCT = set('√∛^_')
U_DELIM = set('()[]{}⟨⟩⌊⌋⌈⌉|‖,;')
U_OTHER = set('∞∂∇∅…⋯ℓℏ')
GREEK_U = set('αβγδεϵζηθϑικλμνξπϖρϱσςτυφϕχψωΓΔΘΛΞΠΣΥΦΨΩ')
MATH_CHARS = U_SET | U_REL | U_OP | U_BIG | U_STRUCT | U_OTHER | GREEK_U | set(SUP) | set(SUB) \
    | {'=', '^', '_', '<', '>', '≤', '≥'}


def _plain_char(c):
    """Math-alphanumeric letters (𝑥, 𝐀 ...) -> their ASCII letter; everything else unchanged."""
    if 0x1D400 <= ord(c) <= 0x1D7FF:
        n = unicodedata.normalize('NFKC', c)
        return n if len(n) == 1 else c
    return c


def unicode_tokens(text):
    out = []
    s = ''.join(_plain_char(c) for c in text)
    i = 0
    while i < len(s):
        c = s[i]
        if c.isspace():
            i += 1
            continue
        if c in SUP or c in SUB:
            mark = '^' if c in SUP else '_'
            j = i
            body = ''
            table = SUP if c in SUP else SUB
            while j < len(s) and s[j] in table:
                body += table[s[j]]
                j += 1
            out.append((mark, 'STRUCT'))
            out += unicode_tokens(body)
            i = j
            continue
        if c.isascii() and c.isalpha():
            j = i
            while j < len(s) and s[j].isascii() and s[j].isalpha():
                j += 1
            word = s[i:j]
            if len(word) == 1:
                out.append((word, 'IDENT'))
            elif word in FUNCS or (word.isupper() and len(word) <= 6):
                out.append((word, 'FUNC'))
            elif len(word) >= 4:
                out.append((word, 'TEXT'))
            else:
                out += [(ch, 'IDENT') for ch in word]
            i = j
            continue
        if c.isdigit():
            m = re.match(r'\d+(?:\.\d+)?', s[i:])
            out.append((m.group(0), 'NUM'))
            i += m.end()
            continue
        if c in GREEK_U:
            cls = 'IDENT'
        elif c in U_SET:
            cls = 'SET'
        elif c in U_REL:
            cls = 'REL'
        elif c in U_OP:
            cls = 'OP'
        elif c in U_BIG:
            cls = 'BIGOP'
        elif c in U_STRUCT:
            cls = 'STRUCT'
        elif c in U_DELIM or c == '.':
            cls = 'PUNCT'
        elif c == '∞':
            cls = 'NUM'
        elif c == ':':
            cls = 'REL'
        else:
            cls = 'OTHER'
        out.append((c, cls))
        i += 1
    return out


_WORD = re.compile(r'\S+')
STRONG_CHARS = MATH_CHARS - set('-*/!\'′″·•')
_STRONG = re.compile(r'[' + re.escape(''.join(sorted(STRONG_CHARS))) + r']|\w\^|\w_\w')
_CALL = re.compile(r'^[A-Za-z]{1,5}\([\w,+\-−]{1,12}\)$')
_WEAK = re.compile(r'^([A-Za-z]|\d+([.,]\d+)?|[+\-*/=<>|:−]|[A-Za-z]\(\w*\)?)$')
_ARTICLES = {'a', 'A', 'I'}
# common 2-3 letter English words; any other 2-3 letter token next to math is a symbol run (xy, mod)
_SHORT_WORDS = set("""of to in is it on as at be by or an we if so no do up us my me he she his her
its our you are was has had not but for and the all any can may one two six ten new old own say see
use way who why how let set get put end yes per via due off out non too far few lot top key law now
then than that this thus also each such some both only very more most less many much from with into
onto over them they what when were will hold give take make case form term type part side step
""".split())


def _balance(text, a, b):
    """Trim unbalanced brackets / quotes and spaces from the edges of a math run."""
    pairs = {'(': ')', '[': ']', '{': '}'}
    for _ in range(4):
        seg = text[a:b]
        if not seg:
            break
        if seg[0] in '"\'' or seg[0].isspace():
            a += 1
            continue
        if seg[-1] in '"\'' or seg[-1].isspace():
            b -= 1
            continue
        if seg[0] in pairs and seg.count(seg[0]) > seg.count(pairs[seg[0]]):
            a += 1
            continue
        closing = {v: k for k, v in pairs.items()}
        if seg[-1] in closing and seg.count(seg[-1]) > seg.count(closing[seg[-1]]):
            b -= 1
            continue
        if seg[-1] in pairs:
            b -= 1
            continue
        break
    return a, b


def detect_runs(text):
    """Plain text -> IR segments with math runs cut out (mode 'inline', src 'unicode').

    A run is a maximal sequence of whitespace-separated tokens that are math-like, containing at
    least one 'strong' token (a math character, x^y, x_y) -- or a lone single-letter variable
    other than a / A / I between words. Trailing sentence punctuation stays in the text."""
    toks = [(m.start(), m.end(), m.group(0)) for m in _WORD.finditer(text)]
    if not toks:
        return [{'k': 't', 'v': text}] if text else []

    def core(w):
        return w.rstrip('.,;:!?)"\'').lstrip('("\'')

    cores = [core(w) for _, _, w in toks]
    strong = [(bool(_STRONG.search(c)) or bool(_CALL.match(w.rstrip('.,;:!?')))) and
              not re.match(r'https?://', w) for c, (_, _, w) in zip(cores, toks)]
    short = [len(c) in (2, 3) and c.isalpha() and c.lower() not in _SHORT_WORDS for c in cores]
    weak = []
    for k, c in enumerate(cores):
        nxt_rel = k + 1 < len(toks) and strong[k + 1] and cores[k + 1][:1] in U_REL | U_OP | set('=<>')
        weak.append(strong[k] or (bool(_WEAK.match(c or '-')) and c not in _ARTICLES)
                    or (c in _ARTICLES and nxt_rel) or short[k])
    lone = [len(c) == 1 and c.isalpha() and c not in _ARTICLES and c.islower() for c in cores]
    spans, k = [], 0
    while k < len(toks):
        if weak[k]:
            j = k
            while j + 1 < len(toks) and weak[j + 1] and not re.search(r'[.;:!?]$', toks[j][2]):
                j += 1
            if any(strong[k:j + 1]) or (j == k and lone[k]):
                a, b = toks[k][0], toks[j][1]
                seg = text[a:b]
                m = re.search(r'[.,;:!?"\']+$', seg)
                if m:
                    b -= len(m.group(0))
                a, b = _balance(text, a, b)
                if b > a:
                    spans.append((a, b))
            k = j + 1
        else:
            k += 1
    segs, last = [], 0
    for a, b in spans:
        if a > last:
            segs.append({'k': 't', 'v': text[last:a]})
        segs.append({'k': 'm', 'v': text[a:b], 'mode': 'inline', 'src': 'unicode'})
        last = b
    if last < len(text):
        segs.append({'k': 't', 'v': text[last:]})
    return segs


# ---------------------------------------------------------------- the math channel

def tokens_of(obj):
    return latex_tokens(obj['v']) if obj.get('src') == 'latex' else unicode_tokens(obj['v'])


def norm_event(surface):
    return re.sub(r'\s+', '', surface)


def math_view(name, objects):
    """The document's math objects as a chaos_series.DocView-compatible record.

    tokens: (surface, class) with delimiters as 'PUNCT'; one 'PUNCT' separator between objects;
    events: IDENT / SET / FUNC tokens, lemma = normalised surface; sentence = object index."""
    tokens, sent, ev_pos, ev_lab = [], [], [], []
    for k, obj in enumerate(objects):
        if k:
            tokens.append(('|', 'PUNCT'))
            sent.append(k - 1)
        for surf, cls in tokens_of(obj):
            if cls in EVENT_CLASSES:
                ev_pos.append(len(tokens))
                ev_lab.append(norm_event(surf))
            tokens.append((surf, cls))
            sent.append(k)
    return {'name': name, 'tokens': tokens, 'event_positions': ev_pos, 'event_lemmas': ev_lab,
            'sentence_of_token': np.array(sent, dtype=np.int64)}

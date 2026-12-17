"""PRF -- math -> English, for the `spoken` variant.

    verbalize(r'\\sum_{i=1}^{n} x_i^2 \\le \\frac{n}{2}', 'latex')
        -> 'the sum over i equals 1 to n of x sub i squared less than or equal to n over 2'

Rule table, not a grammar: it reads math the way a speaker reading the formula aloud would,
closely enough that mathematical vocabulary (sum, integral, limit, union, sigma, reals, ...)
reaches the tagger as words. Single-letter identifiers stay single letters (lemma length 1, so
never schema events); Greek letters and named functions become words (and so can be events).
"""

import re
import unicodedata

import prf_math as pm

REL_W = {'=': 'equals', '<': 'less than', '>': 'greater than', 'le': 'less than or equal to',
         'leq': 'less than or equal to', 'leqslant': 'less than or equal to',
         'ge': 'greater than or equal to', 'geq': 'greater than or equal to',
         'geqslant': 'greater than or equal to', 'ne': 'not equal to', 'neq': 'not equal to',
         'approx': 'approximately', 'sim': 'similar to', 'simeq': 'similar to',
         'equiv': 'congruent to', 'cong': 'isomorphic to', 'in': 'in', 'notin': 'not in',
         'ni': 'contains', 'subset': 'subset of', 'subseteq': 'subset of', 'subsetneq':
         'proper subset of', 'supset': 'superset of', 'supseteq': 'superset of', 'to': 'to',
         'mapsto': 'maps to', 'rightarrow': 'to', 'longrightarrow': 'to', 'Rightarrow': 'implies',
         'implies': 'implies', 'Leftrightarrow': 'if and only if', 'iff': 'if and only if',
         'leftarrow': 'from', 'mid': 'divides', 'nmid': 'does not divide', 'll': 'much less than',
         'gg': 'much greater than', 'propto': 'proportional to', 'perp': 'perpendicular to',
         'models': 'models', 'vdash': 'proves', 'lesssim': 'at most a constant times',
         'gtrsim': 'at least a constant times', 'asymp': 'comparable to', 'coloneqq': 'is defined as',
         'triangleq': 'is defined as', 'prec': 'precedes', 'succ': 'succeeds', 'preceq': 'precedes',
         'succeq': 'succeeds', 'hookrightarrow': 'embeds in', 'twoheadrightarrow': 'onto',
         'parallel': 'parallel to', ':': ''}
OP_W = {'+': 'plus', '-': 'minus', '*': 'times', '/': 'over', 'cdot': 'times', 'times': 'times',
        'pm': 'plus or minus', 'mp': 'minus or plus', 'circ': 'composed with', 'otimes': 'tensor',
        'oplus': 'direct sum', 'cup': 'union', 'cap': 'intersection', 'setminus': 'minus',
        'wedge': 'and', 'vee': 'or', 'neg': 'not', 'lnot': 'not', 'land': 'and', 'lor': 'or',
        'forall': 'for all', 'exists': 'there exists', 'nexists': 'there is no', "'": 'prime',
        'prime': 'prime', '!': 'factorial', 'div': 'divided by', 'ast': 'star', 'star': 'star',
        'dagger': 'dagger', 'odot': 'times', 'sqcup': 'disjoint union', 'bullet': 'dot'}
BIG_W = {'sum': 'the sum', 'prod': 'the product', 'coprod': 'the coproduct', 'int': 'the integral',
         'iint': 'the double integral', 'iiint': 'the triple integral', 'oint': 'the contour integral',
         'bigcup': 'the union', 'bigcap': 'the intersection', 'bigoplus': 'the direct sum',
         'bigotimes': 'the tensor product', 'bigvee': 'the join', 'bigwedge': 'the meet',
         'bigsqcup': 'the disjoint union'}
FUNC_W = {'Pr': 'probability', 'lim': 'the limit', 'limsup': 'the limit superior',
          'liminf': 'the limit inferior', 'sup': 'the supremum', 'inf': 'the infimum',
          'max': 'the maximum', 'min': 'the minimum', 'det': 'the determinant',
          'dim': 'the dimension', 'ker': 'the kernel', 'deg': 'the degree', 'gcd': 'the gcd',
          'exp': 'exp', 'log': 'log', 'ln': 'log', 'Var': 'the variance', 'tr': 'the trace',
          'Tr': 'the trace', 'rank': 'the rank'}
GREEK_W = {'varepsilon': 'epsilon', 'epsilon': 'epsilon', 'vartheta': 'theta', 'varphi': 'phi',
           'varpi': 'pi', 'varrho': 'rho', 'varsigma': 'sigma', 'ell': 'ell', 'hbar': 'h bar',
           'infty': 'infinity', 'partial': 'partial', 'nabla': 'nabla', 'emptyset': 'the empty set',
           'varnothing': 'the empty set', 'aleph': 'aleph', 'imath': 'i', 'jmath': 'j'}
SETS = {'R': 'the reals', 'N': 'the naturals', 'Z': 'the integers', 'Q': 'the rationals',
        'C': 'the complex numbers'}
ACCENT_W = {'hat': 'hat', 'widehat': 'hat', 'bar': 'bar', 'overline': 'bar', 'tilde': 'tilde',
            'widetilde': 'tilde', 'dot': 'dot', 'ddot': 'double dot', 'check': 'check',
            'breve': 'breve', 'underline': 'underline', 'vec': 'vector'}
FONT_W = {'mathcal': 'script', 'mathscr': 'script', 'cal': 'script', 'mathfrak': 'fraktur',
          'mathbf': 'bold', 'boldsymbol': 'bold', 'bm': 'bold', 'bf': 'bold', 'pmb': 'bold',
          'mathsf': 'sans', 'mathtt': 'typewriter', 'mathit': '', 'mathnormal': '', 'rm': '',
          'it': ''}
POWER_W = {'2': 'squared', '3': 'cubed', '-1': 'inverse', "'": 'prime', '\\prime': 'prime',
           'T': 'transpose', '*': 'star', '\\ast': 'star', '\\top': 'transpose', '+': 'plus',
           '-': 'minus', 'c': 'complement', '\\perp': 'perp'}

_TOK = re.compile(r'\\[A-Za-z]+\*?|\\[^A-Za-z]|[A-Za-z]|\d+(?:\.\d+)?|\s+|.', re.S)


def parse(s):
    """Nested lists: brace groups become sub-lists; whitespace dropped."""
    stack = [[]]
    for m in _TOK.finditer(s):
        t = m.group(0)
        if t.isspace():
            continue
        if t == '{':
            stack.append([])
        elif t == '}':
            if len(stack) > 1:
                g = stack.pop()
                stack[-1].append(g)
        else:
            stack[-1].append(t)
    while len(stack) > 1:
        g = stack.pop()
        stack[-1].append(g)
    return stack[0]


def flat(x):
    return ''.join(flat(y) if isinstance(y, list) else y for y in x) if isinstance(x, list) else x


class V:
    def __init__(self, items):
        self.items = items
        self.i = 0

    def take(self):
        if self.i >= len(self.items):
            return None
        x = self.items[self.i]
        self.i += 1
        return x

    def peek(self, k=0):
        return self.items[self.i + k] if self.i + k < len(self.items) else None

    def arg_words(self):
        x = self.take()
        return words(x) if x is not None else ''

    def run(self):
        out, prev = [], None
        while self.i < len(self.items):
            x = self.take()
            w, kind = self.one(x, prev)
            if w:
                out.append(w)
            prev = kind if kind else prev
        return ' '.join(out)

    def limits(self):
        lo = hi = ''
        for _ in range(2):
            if self.peek() == '_':
                self.take()
                lo = self.arg_words()
            elif self.peek() == '^':
                self.take()
                hi = self.arg_words()
            elif self.peek() in ('\\limits', '\\nolimits'):
                self.take()
        return lo, hi

    def one(self, x, prev):
        if x is None or x == '':
            return '', None                 # a dangling ^ / _ at the end of a payload
        if isinstance(x, list):
            return words(x), 'ident'
        if x in ('^', '_'):
            a = self.take()
            raw = flat(a) if a is not None else ''
            if x == '^':
                if raw in POWER_W:
                    return POWER_W[raw], 'ident'
                return 'to the power ' + words(a if isinstance(a, list) else [a]), 'ident'
            return 'sub ' + words(a if isinstance(a, list) else [a]), 'ident'
        if x.startswith('\\'):
            name = x[1:].rstrip('*') if x[1:2].isalpha() else x[1:]
            if name in ('frac', 'dfrac', 'tfrac', 'cfrac'):
                a, b = self.arg_words(), self.arg_words()
                return f'{a} over {b}', 'ident'
            if name in ('binom', 'dbinom', 'tbinom'):
                a, b = self.arg_words(), self.arg_words()
                return f'{a} choose {b}', 'ident'
            if name == 'sqrt':
                if self.peek() == '[':
                    idx = []
                    self.take()
                    while self.peek() not in (']', None):
                        idx.append(self.take())
                    self.take()
                    return f'the {words(idx)}th root of {self.arg_words()}', 'ident'
                return f'the square root of {self.arg_words()}', 'ident'
            if name in BIG_W:
                lo, hi = self.limits()
                w = BIG_W[name]
                if lo:
                    w += f' over {lo}'
                if hi:
                    w += f' to {hi}'
                return w + ' of', 'op'
            if name in ('lim', 'limsup', 'liminf'):
                lo, _ = self.limits()
                return FUNC_W[name] + (f' as {lo}' if lo else '') + ' of', 'op'
            if name in ('max', 'min', 'sup', 'inf'):
                lo, _ = self.limits()
                return FUNC_W[name] + (f' over {lo}' if lo else '') + ' of', 'op'
            if name in pm.FONT:
                a = self.take()
                body = flat(a) if a is not None else ''
                if name in ('mathbb', 'mathbbm', 'mathds'):
                    if '\\' in body:          # \mathbb{\tilde{E}}: speak the inner macro
                        return f'blackboard {words(a if isinstance(a, list) else [a])}'.strip(), 'ident'
                    return SETS.get(body, f'blackboard {body}'), 'ident'
                pre = FONT_W.get(name, '')
                return (f'{pre} {words(a if isinstance(a, list) else [a])}'.strip()), 'ident'
            if name in pm.NAMED:
                a = self.take()
                return re.sub(r'[\\{}]', '', flat(a) if a is not None else ''), 'func'
            if name in pm.TEXTS:
                a = self.take()
                return re.sub(r'[\\{}$]', ' ', flat(a) if a is not None else '').strip(), None
            if name in ACCENT_W:
                a = self.arg_words()
                return (f'vector {a}' if name == 'vec' else f'{a} {ACCENT_W[name]}'), 'ident'
            if name in REL_W:
                return REL_W[name], 'rel'
            if name in OP_W:
                return OP_W[name], 'op'
            if name in FUNC_W:
                return FUNC_W[name], 'func'
            if name in pm.FUNCS:
                return name, 'func'
            if name in GREEK_W:
                return GREEK_W[name], 'ident'
            if name in pm.GREEK:
                return name.lower() if name[0].islower() else 'capital ' + name.lower(), 'ident'
            if name in pm.DOTS:
                return 'and so on', None
            if name in ('{', '}', '|', ',', ';', '!', ' ', 'quad', 'qquad', 'left', 'right',
                        'big', 'Big', 'bigg', 'Bigg', 'bigl', 'bigr', 'Bigl', 'Bigr', 'langle',
                        'rangle', 'lfloor', 'rfloor', 'lceil', 'rceil', 'vert', 'Vert', 'lvert',
                        'rvert', 'displaystyle', 'textstyle', 'colon', 'mid'):
                if name == 'colon':
                    return '', None
                if name in ('lfloor',):
                    return 'the floor of', 'op'
                if name in ('lceil',):
                    return 'the ceiling of', 'op'
                return '', None
            if name in ('\\',):
                return ',', None
            if name in pm.SKIP or name in ('label', 'tag', 'begin', 'end', 'hspace', 'phantom'):
                if name in ('label', 'tag', 'begin', 'end', 'hspace', 'phantom'):
                    self.take()
                return '', None
            return '', None
        if x.isalpha():
            return x, 'ident'
        if x[0].isdigit():
            return x, 'ident'
        if x == '(':
            return ('of' if prev in ('ident', 'func') else ''), None
        if x in (')', '[', ']', '|', '&', '.'):
            return '', None
        if x in ',;':
            return x, None
        if x in REL_W:
            return REL_W[x], 'rel'
        if x in OP_W:
            return OP_W[x], 'op'
        return '', None


def words(items):
    if not isinstance(items, list):
        items = [items]
    return V(items).run()


def _clean(s):
    s = re.sub(r'\s+', ' ', s).strip()
    s = re.sub(r'\s+([,;])', r'\1', s)
    s = re.sub(r'(,\s*)+', ', ', s).strip(' ,')
    return s


def verbalize_latex(latex):
    return _clean(words(parse(latex)))


U_REL = {'=': 'equals', '<': 'less than', '>': 'greater than', '≤': 'less than or equal to',
         '≥': 'greater than or equal to', '≠': 'not equal to', '≈': 'approximately',
         '∼': 'similar to', '≃': 'similar to', '≡': 'congruent to', '≅': 'isomorphic to',
         '∈': 'in', '∉': 'not in', '∋': 'contains', '⊂': 'subset of', '⊆': 'subset of',
         '⊊': 'proper subset of', '⊃': 'superset of', '⊇': 'superset of', '→': 'to', '⟶': 'to',
         '↦': 'maps to', '←': 'from', '⇒': 'implies', '⇔': 'if and only if',
         '↔': 'if and only if', '≪': 'much less than', '≫': 'much greater than',
         '∝': 'proportional to', '⊥': 'perpendicular to', '⊨': 'models', '⊢': 'proves',
         '≲': 'at most a constant times', '≳': 'at least a constant times', '≍': 'comparable to',
         '≔': 'is defined as', '∣': 'divides', '∤': 'does not divide', '↪': 'embeds in',
         '↠': 'onto', ':': ''}
U_OP = {'+': 'plus', '−': 'minus', '-': 'minus', '*': 'times', '/': 'over', '·': 'times',
        '×': 'times', '±': 'plus or minus', '∓': 'minus or plus', '∘': 'composed with',
        '⊗': 'tensor', '⊕': 'direct sum', '∧': 'and', '∨': 'or', '∖': 'minus', '∪': 'union',
        '∩': 'intersection', '÷': 'divided by', '∗': 'star', '⋆': 'star', '¬': 'not',
        '∀': 'for all', '∃': 'there exists', '′': 'prime', '″': 'double prime', '!': 'factorial',
        '†': 'dagger', '⊔': 'disjoint union'}
U_BIG = {'∑': 'the sum of', '∏': 'the product of', '∫': 'the integral of', '∮': 'the contour integral of',
         '⋃': 'the union of', '⋂': 'the intersection of', '⨁': 'the direct sum of',
         '⨂': 'the tensor product of'}
U_SET = {'ℝ': 'the reals', 'ℕ': 'the naturals', 'ℤ': 'the integers', 'ℚ': 'the rationals',
         'ℂ': 'the complex numbers', '𝔽': 'F', 'ℙ': 'P', 'ℍ': 'H', '𝔼': 'the expectation of'}
U_OTHER = {'∞': 'infinity', '∂': 'partial', '∇': 'nabla', '∅': 'the empty set', '…': 'and so on',
           '⋯': 'and so on', 'ℓ': 'ell', 'ℏ': 'h bar', '√': 'the square root of'}


def verbalize_unicode(text):
    toks = pm.unicode_tokens(text)
    out, prev, i = [], None, 0
    while i < len(toks):
        s, c = toks[i]
        i += 1
        if c == 'STRUCT' and s in '^_':
            if i < len(toks):
                nxt = toks[i][0]
                if s == '^' and nxt in POWER_W:
                    out.append(POWER_W[nxt])
                    i += 1
                elif toks[i][0] == '(':
                    j, depth, grp = i, 0, []
                    while j < len(toks):
                        if toks[j][0] == '(':
                            depth += 1
                        elif toks[j][0] == ')':
                            depth -= 1
                            if depth == 0:
                                break
                        grp.append(toks[j][0])
                        j += 1
                    out.append(('to the power ' if s == '^' else 'sub ') +
                               verbalize_unicode(''.join(grp[1:])))
                    i = j + 1
                else:
                    out.append(('to the power ' if s == '^' else 'sub ') + _u_word(nxt))
                    i += 1
            prev = 'ident'
            continue
        if s == '(':
            if prev in ('ident', 'func'):
                out.append('of')
            prev = None
            continue
        w = _u_word(s)
        if w:
            out.append(w)
        prev = 'ident' if c in ('IDENT', 'NUM', 'SET') else ('func' if c == 'FUNC' else c.lower())
    return _clean(' '.join(out))


def _u_word(s):
    if s in U_REL:
        return U_REL[s]
    if s in U_OP:
        return U_OP[s]
    if s in U_BIG:
        return U_BIG[s]
    if s in U_SET:
        return U_SET[s]
    if s in U_OTHER:
        return U_OTHER[s]
    if s in FUNC_W:
        return FUNC_W[s]
    if len(s) == 1 and not s.isascii():
        name = unicodedata.name(s, '')
        m = re.match(r'GREEK (SMALL|CAPITAL) LETTER (\w+)', name)
        if m:
            return m.group(2).lower() if m.group(1) == 'SMALL' else 'capital ' + m.group(2).lower()
        return ''
    if s in '()[]{}|‖,;.⟨⟩⌊⌋⌈⌉':
        return ',' if s in ',;' else ''
    return s


def verbalize(payload, src='latex'):
    return verbalize_latex(payload) if src == 'latex' else verbalize_unicode(payload)

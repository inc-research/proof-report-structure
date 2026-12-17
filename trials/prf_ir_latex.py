"""PRF -- LaTeX source -> IR (prf_ir.py).

    ir = convert(main_tex_path)        # {'meta': ..., 'blocks': [...]}

Steps, in order:
  1. read the main file; strip comments; resolve \\input / \\include / \\subfile recursively;
     evaluate \\newif switches (resolve_conditionals)
  2. collect user macros (\\newcommand, \\renewcommand, \\providecommand, \\DeclareMathOperator,
     parameterless \\def) and \\newtheorem names; expand the macros textually (bounded passes), so
     math payloads and text read as the author's macros render
  3. keep the body (\\begin{document} .. \\end{document}); title from \\title
  4. walk the pylatexenc node tree into typed blocks:
       sectioning      -> heading, and the section path
       theorem-likes   -> theorem_head ("Lemma (name).") + their body as paragraphs
       $..$ \\(..\\)     -> inline math segment
       \\[..\\] and math environments -> display segment inside the running paragraph
       itemize/enumerate/description -> list_item per \\item
       figure/table    -> caption only;  tabular -> table;  verbatim/lstlisting -> code / lean
       thebibliography -> references (kept raw for the predecessor stage, never rendered)
       \\footnote       -> footnote block (kept, not rendered)
       \\cite -> "[1]", \\ref -> "1", \\eqref -> "(1)"  (what a reader of the PDF sees, minus the
       numbering; post_processing records this)

Untrusted input: the source is parsed as data, never compiled or executed.
"""

import pathlib
import re

from pylatexenc import macrospec
from pylatexenc.latex2text import LatexNodes2Text
from pylatexenc.latexwalker import (LatexCharsNode, LatexCommentNode, LatexEnvironmentNode,
                                    LatexGroupNode, LatexMacroNode, LatexMathNode,
                                    LatexSpecialsNode, LatexWalker, get_default_latex_context_db)

import prf_ir as ir

MATH_ENVS = {'equation', 'equation*', 'align', 'align*', 'gather', 'gather*', 'multline',
             'multline*', 'eqnarray', 'eqnarray*', 'displaymath', 'flalign', 'flalign*',
             'alignat', 'alignat*', 'math', 'dmath', 'dmath*', 'subequations'}
LIST_ENVS = {'itemize', 'enumerate', 'description', 'compactitem', 'compactenum', 'inparaenum'}
FLOAT_ENVS = {'figure', 'figure*', 'table', 'table*', 'wrapfigure', 'algorithm', 'algorithm*'}
TABLE_ENVS = {'tabular', 'tabular*', 'tabularx', 'longtable', 'array'}
CODE_ENVS = {'verbatim', 'verbatim*', 'lstlisting', 'minted', 'code', 'Verbatim', 'lean',
             'leancode'}
DROP_ENVS = {'tikzpicture', 'picture', 'comment', 'thebibliography_', 'titlepage', 'center_'}
PASS_ENVS = {'center', 'flushleft', 'flushright', 'quote', 'quotation', 'minipage', 'small',
             'footnotesize', 'enumerate*', 'itemize*', 'abstract', 'document', 'adjustbox',
             'samepage', 'mdframed', 'tcolorbox', 'framed', 'cases'}
SECTION_DEPTH = {'part': 0, 'chapter': 0, 'section': 0, 'subsection': 1, 'subsubsection': 2,
                 'paragraph': 3, 'subparagraph': 4}
TEXT_WRAPPERS = {'emph', 'textbf', 'textit', 'textsl', 'textsc', 'textrm', 'textsf', 'textup',
                 'textmd', 'textnormal', 'underline', 'mbox', 'hbox', 'text', 'textbf*', 'uline',
                 'texttt', 'enquote', 'mathrm', 'fbox', 'makebox', 'framebox', 'hyperlink',
                 'hyperref', 'nolinkurl', 'textcolor', 'colorbox', 'highlight', 'smash'}
DROP_MACROS = {'label', 'index', 'vspace', 'hspace', 'vspace*', 'hspace*', 'noindent', 'medskip',
               'smallskip', 'bigskip', 'centering', 'maketitle', 'tableofcontents', 'newpage',
               'clearpage', 'cleardoublepage', 'pagebreak', 'linebreak', 'nopagebreak',
               'phantomsection', 'addcontentsline', 'thispagestyle', 'pagestyle', 'bibliographystyle',
               'setlength', 'addtolength', 'setcounter', 'addtocounter', 'renewcommand', 'newcommand',
               'providecommand', 'raggedright', 'raggedbottom', 'flushbottom', 'qedhere', 'qed',
               'hfill', 'vfill', 'null', 'relax', 'protect', 'nobreak', 'allowbreak', 'sloppy',
               'normalsize', 'small', 'footnotesize', 'large', 'Large', 'LARGE', 'huge', 'tiny',
               'scriptsize', 'bfseries', 'itshape', 'rmfamily', 'sffamily', 'ttfamily', 'mdseries',
               'upshape', 'normalfont', 'color', 'includegraphics', 'resizebox', 'scalebox',
               'titleformat', 'hypersetup', 'graphicspath', 'usetikzlibrary', 'tikzset',
               'theoremstyle', 'newtheorem', 'numberwithin', 'DeclareMathOperator', 'bibliography',
               'printbibliography', 'nocite', 'markboth', 'markright', 'keywords', 'date',
               'author', 'affil', 'address', 'email', 'and', 'title', 'subjclass',
               'pdfbookmark', 'appendix', 'item', 'par', 'newline', '\\', 'footnotemark',
               'captionsetup', 'ignorespaces', 'unskip', 'leavevmode', 'linewidth', 'textwidth'}
CITE_MACROS = {'cite', 'citep', 'citet', 'citealp', 'citealt', 'citeauthor', 'citeyear',
               'parencite', 'textcite', 'autocite', 'footcite', 'Cite', 'Citet', 'Citep'}
REF_MACROS = {'ref', 'autoref', 'cref', 'Cref', 'nameref', 'pageref', 'vref', 'Vref', 'labelcref',
              'crefrange', 'Crefrange', 'cpageref', 'subref'}
SPECIALS = {'~': ' ', '--': '–', '---': '—', '``': '"', "''": '"', '&': ' ', '!`': '¡',
            '?`': '¿', '#': '#'}


# ---------------------------------------------------------------- 1. read, comments, inputs

def strip_comments(s):
    out = []
    for line in s.split('\n'):
        m = re.search(r'(?<!\\)%', line)
        while m and _escaped(line, m.start()):
            m = re.search(r'(?<!\\)%', line[m.start() + 1:])
        out.append(line[:m.start()] if m else line)
    s = '\n'.join(out)
    return re.sub(r'\\begin\{comment\}.*?\\end\{comment\}', '', s, flags=re.S)


def _escaped(line, i):
    k = i - 1
    n = 0
    while k >= 0 and line[k] == '\\':
        n += 1
        k -= 1
    return n % 2 == 1


INPUT_ALIAS = re.compile(r'\\(?:def\s*\\([A-Za-z]+)\s*\{\s*\\(?:input|include)\s*\}|'
                         r'let\s*\\([A-Za-z]+)\s*=?\s*\\(?:input|include)(?![A-Za-z])|'
                         r'(?:re)?newcommand\s*\{?\s*\\([A-Za-z]+)\s*\}?\s*\{\s*\\(?:input|include)\s*\})')


def resolve_inputs(path, root, depth=0, seen=None, aliases=None):
    r"""The main file with every \input / \include(*) / \subfile spliced in, recursively.

    Also the braceless plain-TeX form (\input intro) and simple aliases of \input
    (\def\inplude{\input}, \let\x\input, \newcommand{\x}{\input}).
    """
    seen = set() if seen is None else seen
    if depth > 12:
        raise ValueError('\\input nesting too deep')
    text = strip_comments(path.read_text(encoding='utf-8', errors='replace'))
    seen.add(path.resolve())
    aliases = set(aliases or ())
    for m in INPUT_ALIAS.finditer(text):
        aliases.add(next(g for g in m.groups() if g))

    def splice(name):
        for base in (path.parent, root):
            for cand in (base / name, base / f'{name}.tex'):
                c = cand.resolve()
                if cand.is_file() and str(c).startswith(str(root.resolve())) and c not in seen:
                    return '\n' + resolve_inputs(cand, root, depth + 1, seen, aliases) + '\n'
        return ''          # missing / out-of-tree input: dropped, counted below
    text = re.sub(r'\\(input|include|subfile)\*?\s*\{([^}]+)\}', lambda m: splice(m.group(2).strip()),
                  text)
    if aliases:     # an alias's argument is a file name (never its own definition, {\input})
        text = re.sub(r'\\(' + '|'.join(sorted(map(re.escape, aliases))) + r')(?![A-Za-z])\s*'
                      r'\{([^}\\]+)\}', lambda m: splice(m.group(2).strip()), text)
    return re.sub(r'\\input[ \t]+([A-Za-z0-9_./-]+)', lambda m: splice(m.group(1)), text)


# \if... names that are macros taking arguments (or math), not TeX conditionals closed by \fi
NOT_CONDITIONALS = {'iff', 'ifthenelse', 'ifblank', 'ifstrequal', 'ifstrempty', 'iftoggle',
                    'ifdefstring', 'ifdefempty', 'ifnumcomp', 'ifbool', 'ifboolexpr'}


def resolve_conditionals(s):
    """Evaluate \\newif switches textually: keep the branch the switch selects, drop the other.

    The switch is false unless the preamble sets \\<name>true (the last setting wins), as TeX
    does. Other \\if... conditionals are only counted, so a \\fi closes the right one; their
    text is left as it is. Returns (text, {name: value}); if the \\if / \\else / \\fi structure
    does not balance, the text is returned unchanged and the map holds 'unbalanced'.
    """
    names = sorted(set(re.findall(r'\\newif\s*\\if([A-Za-z]+)', s)), key=len, reverse=True)
    if not names:
        return s, {}
    alt = '|'.join(map(re.escape, names))
    t = re.sub(r'\\newif\s*\\if(?:' + alt + r')(?![A-Za-z])', '', s)
    m0 = t.find('\\begin{document}')
    state = dict.fromkeys(names, False)
    for m in re.finditer(r'\\(' + alt + r')(true|false)(?![A-Za-z])', t[:m0 if m0 >= 0 else len(t)]):
        state[m.group(1)] = m.group(2) == 'true'
    t = re.sub(r'\\(?:' + alt + r')(?:true|false)(?![A-Za-z])', '', t)
    out, stack, i = [], [], 0       # frame: [is_switch, value, in_else]

    def active():
        return all(not f[0] or f[1] != f[2] for f in stack)
    for m in re.finditer(r'\\(if[A-Za-z]*|else|fi)(?![A-Za-z])', t):
        tok = m.group(1)
        if tok in NOT_CONDITIONALS:
            continue
        if active():
            out.append(t[i:m.start()])
        i = m.end()
        if tok == 'else' or tok == 'fi':
            if not stack:
                return s, {'_': 'unbalanced'}
            top = stack[-1]
            if tok == 'else':
                top[2] = True
            else:
                stack.pop()
            if not top[0] and active():
                out.append(m.group(0))      # a counted conditional keeps its own tokens
        elif tok[2:] in state:
            stack.append([True, state[tok[2:]], False])
        else:
            keep = active()
            stack.append([False, None, False])
            if keep:
                out.append(m.group(0))
    if stack:
        return s, {'_': 'unbalanced'}
    out.append(t[i:])
    return ''.join(out), state


# ---------------------------------------------------------------- 2. macros

def read_group(s, i):
    """(content, end) of the brace group starting at s[i] == '{'."""
    if i >= len(s) or s[i] != '{':
        return None, i
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c == '\\':
            continue
        if c == '{' and (j == 0 or s[j - 1] != '\\'):
            depth += 1
        elif c == '}' and s[j - 1] != '\\':
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
    return None, i


def skip_ws(s, i):
    while i < len(s) and s[i] in ' \t\n':
        i += 1
    return i


def collect_macros(s):
    """{name: (n_args, default_or_None, body)} and the theorem env -> display-name map."""
    macros, theorems = {}, {}
    for m in re.finditer(r'\\(newcommand|renewcommand|providecommand|DeclareRobustCommand)\*?\s*'
                         r'(\{\s*\\([A-Za-z]+)\s*\}|\\([A-Za-z]+))', s):
        name = m.group(3) or m.group(4)
        i = skip_ws(s, m.end())
        n, default = 0, None
        mm = re.match(r'\[(\d)\]', s[i:])
        if mm:
            n = int(mm.group(1))
            i = skip_ws(s, i + mm.end())
            md = re.match(r'\[([^\]]*)\]', s[i:])
            if md:
                default = md.group(1)
                i = skip_ws(s, i + md.end())
        body, _ = read_group(s, i)
        if body is not None and '@' not in name:
            macros[name] = (n, default, body)
    for m in re.finditer(r'\\DeclareMathOperator\*?\s*\{?\s*\\([A-Za-z]+)\s*\}?\s*', s):
        body, _ = read_group(s, m.end())
        if body is not None:
            macros[m.group(1)] = (0, None, r'\operatorname{' + body + '}')
    for m in re.finditer(r'\\def\s*\\([A-Za-z]+)\s*(?=\{)', s):
        body, _ = read_group(s, m.end())
        if body is not None and '#' not in body:
            macros.setdefault(m.group(1), (0, None, body))
    for m in re.finditer(r'\\newtheorem\*?\s*\{([^}]+)\}\s*(?:\[[^\]]*\])?\s*(?=\{)', s):
        name, _ = read_group(s, m.end())         # balanced: {\bf Theorem}, {$\triangleleft$ Remark}
        if name is not None:
            theorems[m.group(1).strip()] = name.strip()
    for m in re.finditer(r'\\declaretheorem(?:\[[^\]]*name\s*=\s*([^,\]]+)[^\]]*\])?\{([^}]+)\}', s):
        theorems[m.group(2).strip()] = (m.group(1) or m.group(2)).strip().title()
    # a body that calls its own name cannot terminate under textual expansion (AMS-TeX \Bbb
    # calls \Bbb@, read here as \Bbb + '@'): such macros are left unexpanded
    macros = {k: v for k, v in macros.items()
              if not re.search(r'\\' + re.escape(k) + r'(?![A-Za-z])', v[2])}
    return macros, theorems


ENV_DELIM = re.compile(r'\\(begin|end)\s*\{')
EXPAND_CAP = 6        # a pass may not grow the text past 6x its unexpanded length


def theorem_name(name, macros):
    """A theorem display name as the reader sees it. A plain name is returned unchanged; one
    holding markup (LyX's \\protect\\theoremname, {\\bf Theorem}, \\textbf{Remark}, $..$) is
    macro-expanded and reduced to its text."""
    if not re.search(r'[\\$]', name):
        return name
    t = expand(name, macros)
    t = re.sub(r'\$[^$]*\$', ' ', t)                       # a math ornament ($\\triangleleft$)
    t = re.sub(r'\\(ref|cref|Cref|autoref|eqref)\s*\{[^}]*\}', ' ', t)
    t = LatexNodes2Text().latex_to_text(t)
    # a name that is only a cross-reference (\\newtheorem*{main}{\\Cref{thm:main}}) reads as a theorem
    return re.sub(r'\s+', ' ', t.replace('~', ' ')).strip(' .:') or 'Theorem'


def expand(s, macros, passes=8):
    if not macros:
        return s
    s0 = s
    pat = re.compile(r'\\(' + '|'.join(sorted(map(re.escape, macros), key=len, reverse=True))
                     + r')(?![A-Za-z])')
    for _ in range(passes):
        out, i, changed = [], 0, False
        for m in pat.finditer(s):
            if m.start() < i:
                continue
            n, default, body = macros[m.group(1)]
            j = m.end()
            args = []
            if n and default is not None:
                md = re.match(r'\s*\[([^\]]*)\]', s[j:])
                if md:
                    args.append(md.group(1))
                    j += md.end()
                else:
                    args.append(default)
            while len(args) < n:
                k = skip_ws(s, j)
                g, e = read_group(s, k)
                if g is None:
                    mm = re.match(r'\\[A-Za-z]+|\S', s[k:])
                    if not mm:
                        break
                    g, e = mm.group(0), k + mm.end()
                args.append(g)
                j = e
            if len(args) < n:
                continue
            rep = body
            for a_i, a in enumerate(args, 1):
                rep = rep.replace(f'#{a_i}', a)
            out.append(s[i:m.start()])
            # a parameterless body is grouped, as TeX would scope it -- except one that opens
            # or closes an environment (\newcommand{\ee}{\end{equation}}): braces would
            # unbalance it
            out.append('{' + rep + '}' if n == 0 and not ENV_DELIM.search(rep) else rep)
            i = j
            changed = True
        out.append(s[i:])
        if len(out) and sum(map(len, out)) > EXPAND_CAP * max(1, len(s0)):
            break                       # runaway (mutually recursive macros): keep the last pass
        s = ''.join(out)
        if not changed:
            break
    return s


def remove_definitions(s):
    """Drop macro definition statements from the body (they are collected already)."""
    out, i = [], 0
    pat = re.compile(r'\\(newcommand|renewcommand|providecommand|DeclareRobustCommand|'
                     r'DeclareMathOperator)\*?')
    for m in pat.finditer(s):
        if m.start() < i:
            continue
        j = skip_ws(s, m.end())
        g, e = read_group(s, j)
        if g is None:
            mm = re.match(r'\\[A-Za-z]+', s[j:])
            if not mm:
                continue
            e = j + mm.end()
        j = skip_ws(s, e)
        while re.match(r'\[[^\]]*\]', s[j:]):
            j = skip_ws(s, j + re.match(r'\[[^\]]*\]', s[j:]).end())
        g, e2 = read_group(s, j)
        if g is None:
            continue
        out.append(s[i:m.start()])
        i = e2
    out.append(s[i:])
    return ''.join(out)


# ---------------------------------------------------------------- 3. walk

def latex_db():
    db = get_default_latex_context_db()
    specs = [macrospec.MacroSpec('texorpdfstring', '{{'), macrospec.MacroSpec('href', '{{'),
             macrospec.MacroSpec('url', '{'), macrospec.MacroSpec('cref', '{'),
             macrospec.MacroSpec('Cref', '{'), macrospec.MacroSpec('autoref', '{'),
             macrospec.MacroSpec('eqref', '{'), macrospec.MacroSpec('citep', '*[[{'),
             macrospec.MacroSpec('citet', '*[[{'), macrospec.MacroSpec('citealp', '*[[{'),
             macrospec.MacroSpec('hyperref', '[{'), macrospec.MacroSpec('textcolor', '{{'),
             macrospec.MacroSpec('caption', '*[{'), macrospec.MacroSpec('subcaption', '[{'),
             macrospec.MacroSpec('footnote', '[{'), macrospec.MacroSpec('nameref', '{'),
             macrospec.MacroSpec('crefrange', '{{'), macrospec.MacroSpec('includegraphics', '*[{'),
             macrospec.MacroSpec('resizebox', '*{{{'), macrospec.MacroSpec('scalebox', '{[{'),
             macrospec.MacroSpec('setlength', '{{'), macrospec.MacroSpec('setcounter', '{{'),
             macrospec.MacroSpec('addtocounter', '{{'), macrospec.MacroSpec('color', '[{'),
             macrospec.MacroSpec('colorbox', '{{'), macrospec.MacroSpec('makebox', '[[{'),
             macrospec.MacroSpec('hyperlink', '{{'), macrospec.MacroSpec('enquote', '{'),
             macrospec.MacroSpec('thispagestyle', '{'), macrospec.MacroSpec('pdfbookmark', '[{{'),
             macrospec.MacroSpec('addcontentsline', '{{{'), macrospec.MacroSpec('keywords', '{'),
             macrospec.MacroSpec('subjclass', '[{'), macrospec.MacroSpec('affil', '[{'),
             macrospec.MacroSpec('email', '{'), macrospec.MacroSpec('address', '{'),
             macrospec.MacroSpec('graphicspath', '{'), macrospec.MacroSpec('tikzset', '{'),
             macrospec.MacroSpec('usetikzlibrary', '{'), macrospec.MacroSpec('hypersetup', '{'),
             macrospec.MacroSpec('captionsetup', '[{'), macrospec.MacroSpec('numberwithin', '{{'),
             macrospec.MacroSpec('theoremstyle', '{'), macrospec.MacroSpec('uline', '{'),
             macrospec.MacroSpec('highlight', '{'), macrospec.MacroSpec('smash', '[{'),
             macrospec.MacroSpec('labelcref', '{'), macrospec.MacroSpec('cpageref', '{'),
             macrospec.MacroSpec('subref', '{'), macrospec.MacroSpec('Crefrange', '{{'),
             macrospec.MacroSpec('nolinkurl', '{'), macrospec.MacroSpec('thanks', '{'),
             macrospec.MacroSpec('bibliographystyle', '{'), macrospec.MacroSpec('bibliography', '{'),
             macrospec.MacroSpec('pagestyle', '{'), macrospec.MacroSpec('nocite', '{'),
             macrospec.MacroSpec('printbibliography', '['), macrospec.MacroSpec('markboth', '{{'),
             macrospec.MacroSpec('markright', '{'), macrospec.MacroSpec('date', '{'),
             macrospec.MacroSpec('author', '[{'), macrospec.MacroSpec('title', '[{'), macrospec.MacroSpec('parencite', '[[{'),
             macrospec.MacroSpec('textcite', '[[{'), macrospec.MacroSpec('autocite', '[[{')]
    db.add_context_category('prf', macros=specs, prepend=True)
    return db


class Walker:
    def __init__(self, theorems):
        self.theorems = {k.lower(): v for k, v in theorems.items()}
        self.blocks = []
        self.cur = None           # running paragraph segments
        self.section = []
        self.appendix = False
        self.missing = {'unknown_macros': {}, 'unknown_envs': {}}
        self.l2t = LatexNodes2Text(math_mode='verbatim', strict_latex_spaces=True)
        self.list_label = None
        self.thanks = []

    # paragraph handling
    def text(self, v):
        if self.cur is None:
            if not v.strip():
                return
            self.cur = []
        self.cur.append({'k': 't', 'v': v})

    def seg(self, s):
        if self.cur is None:
            self.cur = []
        self.cur.append(s)

    def flush(self, btype='para', label=''):
        if self.cur:
            ptype = 'list_item' if self.list_label is not None and btype == 'para' else btype
            self.blocks.append(ir.block(ptype, self.cur, self.path(),
                                        label or (self.list_label or '')))
        self.cur = None

    def path(self):
        return (['Appendix'] if self.appendix else []) + [s for s in self.section if s]

    def add(self, btype, segments, label=''):
        self.flush()
        self.blocks.append(ir.block(btype, segments, self.path(), label))

    # helpers
    def arg(self, node, k):
        a = node.nodeargd.argnlist if node.nodeargd else []
        return a[k] if 0 <= k < len(a) else None

    def plain(self, node):
        """Plain text of a node (no math kept), for headings and labels."""
        if node is None:
            return ''
        sub = Walker(self.theorems)
        sub.walk([node] if not isinstance(node, list) else node)
        sub.flush()
        return re.sub(r'\s+', ' ', ' '.join(ir.text_of(b, math='', code='')
                                            for b in sub.blocks)).strip()

    def inline_of(self, node):
        """Segments of a node as running text (math kept), for titles and captions."""
        sub = Walker(self.theorems)
        sub.walk(node.nodelist if isinstance(node, LatexGroupNode) else [node])
        sub.flush()
        segs = []
        for k, b in enumerate(sub.blocks):
            segs += ([{'k': 't', 'v': ' '}] if k else []) + b['segments']
        if segs and segs[-1]['k'] == 't':
            segs[-1] = {**segs[-1], 'v': segs[-1]['v'].rstrip()}
        return segs

    def math(self, latex, mode):
        latex = latex.strip()
        tail = ''
        if mode == 'display':
            m = re.search(r'\s*([.,;:])\s*(\\[,;!]|\\quad|\\qquad|\s|~)*$', latex)
            if m:
                tail = m.group(1)
                latex = latex[:m.start()].rstrip()
        if latex:
            self.seg({'k': 'm', 'v': latex, 'mode': mode, 'src': 'latex'})
        if tail:
            self.text(tail + ' ')

    # the walk
    def walk(self, nodes):
        for n in nodes:
            if n is None or isinstance(n, LatexCommentNode):
                continue
            if isinstance(n, LatexCharsNode):
                parts = re.split(r'\n[ \t]*\n', n.chars)
                for k, p in enumerate(parts):
                    if k:
                        self.flush()
                    self.text(p)
            elif isinstance(n, LatexMathNode):
                inner = ''.join(x.latex_verbatim() for x in n.nodelist)
                self.math(inner, 'inline' if n.displaytype == 'inline' else 'display')
            elif isinstance(n, LatexSpecialsNode):
                self.text(SPECIALS.get(n.specials_chars, n.specials_chars))
            elif isinstance(n, LatexGroupNode):
                self.walk(n.nodelist)
            elif isinstance(n, LatexMacroNode):
                self.macro(n)
            elif isinstance(n, LatexEnvironmentNode):
                self.env(n)

    def macro(self, n):
        name = n.macroname
        if name.startswith('prfmath') and getattr(self, 'lifted', None) is not None:
            payload, mode = self.lifted[int(''.join(str('abcdefghij'.index(ch)) for ch in name[7:]))]
            self.math(payload, mode)
            return
        base = name.rstrip('*')
        if base in SECTION_DEPTH:
            nargs = len(n.nodeargd.argnlist) if n.nodeargd else 0
            tnode = self.arg(n, 2) or self.arg(n, nargs - 1)
            title = self.plain(tnode)
            tsegs = self.inline_of(tnode) if tnode is not None else []
            d = SECTION_DEPTH[base]
            self.flush()
            self.section = self.section[:d] + [''] * max(0, d - len(self.section)) + [title]
            self.blocks.append(ir.block('heading', tsegs or [{'k': 't', 'v': title}],
                                        self.path(), label=base))
        elif name == 'appendix':
            self.flush()
            self.appendix = True
            self.section = []
        elif name in ('par', 'newline', '\\', 'linebreak') and name == 'par':
            self.flush()
        elif name == 'item':
            self.flush()
            lab = self.arg(n, 0)
            self.list_label = self.plain(lab) if lab is not None else '•'
            if lab is not None and self.list_label:
                self.text(self.list_label + ' ')
        elif base in CITE_MACROS:
            self.text('[1]')
        elif base in REF_MACROS:
            self.text('1')
        elif name == 'eqref':
            self.text('(1)')
        elif name in ('footnote',):
            body = self.arg(n, 1)
            if body is not None:
                saved, self.cur = self.cur, None
                self.walk(body.nodelist if isinstance(body, LatexGroupNode) else [body])
                fsegs = self.cur or []
                self.cur = saved
                self.blocks.append(ir.block('footnote', fsegs, self.path()))
        elif name in ('url', 'nolinkurl'):
            self.seg({'k': 'c', 'v': self.plain(self.arg(n, 0))})
        elif name == 'href':
            self.walk([self.arg(n, 1)])
        elif name == 'texorpdfstring':
            self.walk([self.arg(n, 0)])
        elif name in ('caption', 'subcaption'):
            body = self.arg(n, 2) if name == 'caption' else self.arg(n, 1)
            if body is not None:
                self.add('caption', self.inline_of(body))
        elif name in ('textcolor', 'colorbox'):
            self.walk([self.arg(n, 1)])
        elif base in TEXT_WRAPPERS:
            args = [a for a in (n.nodeargd.argnlist if n.nodeargd else []) if a is not None]
            if args:
                self.walk([args[-1]])
        elif base in DROP_MACROS or name in DROP_MACROS:
            return
        elif name == 'thanks':
            self.thanks.append(self.plain(self.arg(n, 0)))
        elif name == ' ':
            self.text(' ')
        elif name in ('ldots', 'dots', 'cdots', 'textellipsis'):
            self.text('...')
        else:
            t = self.l2t.nodelist_to_text([n])
            if t.strip():
                self.text(t)
            else:
                args = [a for a in (n.nodeargd.argnlist if n.nodeargd else []) if a is not None]
                if args:
                    self.walk(args)
                else:
                    self.missing['unknown_macros'][name] = \
                        self.missing['unknown_macros'].get(name, 0) + 1

    def env(self, n):
        e = n.environmentname
        el = e.rstrip('*').lower()
        if e in MATH_ENVS:
            inner = ''.join(x.latex_verbatim() for x in n.nodelist)
            self.math(inner, 'display')
        elif el in self.theorems or el in ir.THEOREM_KINDS:
            self.flush()
            name = self.theorems.get(el, el.title())
            opt = self.arg(n, 0)
            title = self.plain(opt) if isinstance(opt, LatexGroupNode) else ''
            nodes = list(n.nodelist)
            if not title and nodes and isinstance(nodes[0], LatexCharsNode):
                m = re.match(r'\s*\[([^\]]*)\]', nodes[0].chars)
                if m:
                    title = m.group(1).strip()
                    nodes[0] = LatexCharsNode(parsing_state=nodes[0].parsing_state,
                                              chars=nodes[0].chars[m.end():],
                                              pos=nodes[0].pos, len=nodes[0].len)
            head = name if el == 'proof' else f'{name} 1'
            tsegs = self.inline_of(opt) if isinstance(opt, LatexGroupNode) else \
                ([{'k': 't', 'v': title}] if title else [])
            if tsegs and el != 'proof':
                segs = [{'k': 't', 'v': head + ' ('}] + tsegs + [{'k': 't', 'v': ').'}]
            elif tsegs:
                segs = [{'k': 't', 'v': head + ' '}] + tsegs + [{'k': 't', 'v': '.'}]
            else:
                segs = [{'k': 't', 'v': head + '.'}]
            self.blocks.append(ir.block('theorem_head', segs, self.path(), label=el))
            self.walk(nodes)
            self.flush()
        elif e in LIST_ENVS:
            self.flush()
            outer = self.list_label
            self.list_label = '•'
            self.walk(n.nodelist)
            self.flush()
            self.list_label = outer
        elif e in FLOAT_ENVS:
            self.flush()
            for x in n.nodelist:
                self._captions(x)
        elif e in TABLE_ENVS:
            self.add('table', [{'k': 't', 'v': self.l2t.nodelist_to_text(n.nodelist)}])
        elif e in CODE_ENVS:
            code = ''.join(x.latex_verbatim() for x in n.nodelist)
            self.add('lean' if 'lean' in e.lower() or 'lean' in code[:200].lower() else 'code',
                     [{'k': 'c', 'v': code}])
        elif e == 'thebibliography':
            self.flush()
            self.blocks.append(ir.block('references', [{'k': 't', 'v': n.latex_verbatim()}],
                                        self.path()))
        elif e == 'abstract':
            self.flush()
            self.section = ['Abstract']
            self.blocks.append(ir.block('heading', [{'k': 't', 'v': 'Abstract'}], self.path(),
                                        label='abstract'))
            self.walk(n.nodelist)
            self.flush()
            self.section = []
        elif e in DROP_ENVS:
            return
        else:
            if e not in PASS_ENVS:
                self.missing['unknown_envs'][e] = self.missing['unknown_envs'].get(e, 0) + 1
            self.walk(n.nodelist)

    def _captions(self, node):
        if isinstance(node, LatexMacroNode) and node.macroname in ('caption', 'subcaption'):
            self.macro(node)
        elif isinstance(node, (LatexEnvironmentNode, LatexGroupNode)):
            for x in node.nodelist:
                self._captions(x)


# ---------------------------------------------------------------- 4. entry point

def find_main(folder):
    """The file holding \\begin{document} (prefer main/paper/ms names when several do)."""
    cands = [p for p in sorted(folder.rglob('*.tex'))
             if '\\begin{document}' in strip_comments(p.read_text(encoding='utf-8',
                                                                  errors='replace'))]
    if not cands:
        raise FileNotFoundError(f'no \\begin{{document}} under {folder}')
    pref = [p for p in cands if p.stem.lower() in ('main', 'paper', 'ms', 'article', 'manuscript')]
    return (pref or cands)[0]


MATH_REPAIR_ABOVE = 8_000   # chars in one math object; AI max 738, human gap 3.9k -> 13.9k
VERBATIM = re.compile(r'\\begin\{(verbatim\*?|lstlisting|minted|Verbatim|lean|leancode|code)\}')
_CLOSE = {'$': '$', '$$': '$$', '\\(': '\\)', '\\[': '\\]'}


def _letters(k):
    return ''.join('abcdefghij'[int(d)] for d in str(k))


def _env_end(s, i, name):
    """Index of the \\end{name} matching a \\begin{name} whose body starts at i, or None."""
    depth = 1
    for m in re.finditer(r'\\(begin|end)\s*\{' + re.escape(name) + r'\}', s[i:]):
        depth += 1 if m.group(1) == 'begin' else -1
        if depth == 0:
            return i + m.start()
    return None


def repair_math(s):
    """TeX's own recovery for broken math, used only when a parse has run away.

    Returns (text, lifted, repairs). Every $..$, $$..$$, \(..\) and \[..\] span is lifted out
    and replaced by one control word \prfmath<k in letters>{} (lifted[k] = (payload, mode)), so the LaTeX parser never reads a
    math interior (pylatexenc can lose a brace-balanced span such as
    ${{\mathpalette\raisebox{\depth}{\chi}}_\delta$ and run to the end of the paper).
    Spans follow TeX: math cannot cross a paragraph, so at a blank line (or at the '}' closing the
    group the math opened in) an open span is closed, as after "Missing $ inserted"; a $ inside
    a group nested in math (\mbox{$x$}) is dropped; \( \) \[ \] inside math read as brackets, and
    with nothing to close are dropped. A math environment is lifted whole, up to its matching
    \end (found textually), with nested $ dropped. Verbatim text is copied as is.
    """
    out, lifted, i, n, fixes = [], [], 0, len(s), 0
    mode, depth, open_depth, start = None, 0, 0, 0

    def close():
        nonlocal mode
        payload = ''.join(out[start:])
        del out[start:]
        out.append('\\prfmath' + _letters(len(lifted)) + '{}')
        lifted.append((payload, 'display' if mode in ('$$', '\\[') else 'inline'))
        mode = None

    def open_(m):
        nonlocal mode, open_depth, start
        mode, open_depth, start = m, depth, len(out)
    while i < n:
        c = s[i]
        if c == '\\':
            m = VERBATIM.match(s, i)
            if m and mode is None:
                e = s.find('\\end{' + m.group(1) + '}', m.end())
                e = n if e < 0 else e + len('\\end{' + m.group(1) + '}')
                out.append(s[i:e]); i = e
                continue
            m = re.match(r'\\verb\*?([^A-Za-z\s*])', s[i:])
            if m:
                e = s.find(m.group(1), i + m.end())
                e = n if e < 0 else e + 1
                out.append(s[i:e]); i = e
                continue
            m = re.match(r'\\begin\s*\{([^}]*)\}', s[i:])
            if m and m.group(1) in MATH_ENVS and mode is None:
                e = _env_end(s, i + m.end(), m.group(1))
                if e is not None:               # lift the environment's inner text, as env() does
                    inner = s[i + m.end():e]
                    inner, k = re.subn(r'(?<!\\)\$', '', inner)
                    fixes += k
                    out.append('\\prfmath' + _letters(len(lifted)) + '{}')
                    lifted.append((inner, 'display'))
                    i = e + len('\\end{%s}' % m.group(1))
                    continue
            tok = s[i:i + 2]
            if tok in ('\\(', '\\[', '\\)', '\\]'):
                if mode is None and tok in ('\\(', '\\['):
                    open_(tok)
                elif depth == open_depth and mode == {'\\)': '\\(', '\\]': '\\['}.get(tok):
                    close()
                elif mode is None:
                    fixes += 1                  # a stray closer
                else:
                    out.append(tok[1]); fixes += 1
                i += 2
                continue
            m = re.match(r'\\([A-Za-z]+|.)', s[i:], re.S)
            out.append(m.group(0)); i += m.end()
            continue
        if c == '{':
            depth += 1
        elif c == '}':
            if mode is not None and depth == open_depth:
                close(); fixes += 1
            depth -= 1
        elif c == '\n' and mode is not None and re.match(r'\n[ \t]*\n', s[i:]):
            close(); fixes += 1
        elif c == '$':
            dbl = s.startswith('$$', i)
            if mode is None:
                open_('$$' if dbl else '$'); i += 2 if dbl else 1
                continue
            if depth > open_depth or mode in ('\\(', '\\['):
                fixes += 1; i += 1              # $ nested in math: drop
                continue
            if mode == '$$' and not dbl:
                fixes += 1
            i += 2 if (mode == '$$' and dbl) else 1
            close()
            continue
        out.append(c); i += 1
    if mode is not None:
        close(); fixes += 1
    return ''.join(out), lifted, fixes


DRAWING_ENVS = ('tikzpicture', 'picture')


def cut_drawings(body, full):
    """Drawings are dropped from every variant; cut them out of the text before parsing.

    Parsed as LaTeX, TikZ code can swallow the rest of a paper (a \foreach variable named
    \label eats a brace group). Also cut: environments defined by \newenvironment whose opening
    code begins a drawing (\newenvironment{mypic}{\begin{center}\begin{tikzpicture}..}{..}).
    Returns (body, number cut).
    """
    names = set(DRAWING_ENVS)
    for m in re.finditer(r'\\(?:re)?newenvironment\s*\{([^}]+)\}\s*(?:\[\d\])?\s*\{', full):
        begin_code, _ = read_group(full, m.end() - 1)
        if begin_code and re.search(r'\\begin\s*\{(?:%s)\}' % '|'.join(DRAWING_ENVS), begin_code):
            names.add(m.group(1).strip())
    pat = re.compile(r'\\begin\s*\{(' + '|'.join(map(re.escape, sorted(names))) + r')\}')
    out, i, n = [], 0, 0
    while True:
        m = pat.search(body, i)
        if not m:
            break
        e = _env_end(body, m.end(), m.group(1))
        if e is None:
            break
        out.append(body[i:m.start()])
        i = e + len('\\end{%s}' % m.group(1))
        n += 1
    out.append(body[i:])
    return ''.join(out), n


def _walk(body, title_tex, theorems, lifted=None):
    db = latex_db()
    w = Walker(theorems)
    w.lifted = lifted
    tw = None
    if title_tex:
        tw = Walker(theorems)
        tw.walk(LatexWalker(title_tex, latex_context=db, tolerant_parsing=True).get_latex_nodes()[0])
        tw.flush()
        segs = [s for b in tw.blocks for s in b['segments'] + [{'k': 't', 'v': ' '}]]
        w.blocks.append(ir.block('title', segs))
    nodes = LatexWalker(body, latex_context=db, tolerant_parsing=True).get_latex_nodes()[0]
    w.walk(nodes)
    w.flush()
    return w, tw, ir.tidy(w.blocks)


def convert(main_path, root=None):
    main_path = pathlib.Path(main_path)
    root = pathlib.Path(root or main_path.parent)
    full = resolve_inputs(main_path, root)
    full, switches = resolve_conditionals(full)
    macros, theorems = collect_macros(full)
    theorems = {k: theorem_name(v, macros) for k, v in theorems.items()}
    mt = re.search(r'\\title\s*(\[[^\]]*\])?\s*\{', full)
    title_tex = read_group(full, mt.end() - 1)[0] if mt else ''
    m0, m1 = full.find('\\begin{document}'), full.rfind('\\end{document}')
    if m1 < m0:     # the only \end{document} is in a preamble definition (\def\bye{...})
        m1 = -1
    body = full[m0 + len('\\begin{document}'):m1 if m1 > 0 else len(full)]
    body = remove_definitions(body)
    body = expand(body, macros)
    body, drawings = cut_drawings(body, full)
    # a theorem environment named with characters outside [A-Za-z0-9*] (\\newtheorem{thm'},
    # {thm:main}, {def/thm*}) is not parsed as an environment: rename it, in the text and the
    # theorem map alike (' -> prime, any other such character -> x)
    def _safe(name):
        return re.sub(r'[^A-Za-z0-9*]', lambda m: 'prime' if m.group(0) == "'" else 'x', name)
    odd = [k for k in theorems if _safe(k) != k]
    if odd:
        alt = '|'.join(map(re.escape, sorted(odd, key=len, reverse=True)))
        body = re.sub(r'\\(begin|end)\s*\{(' + alt + r')\}',
                      lambda m: '\\%s{%s}' % (m.group(1), _safe(m.group(2))), body)
        theorems = {_safe(k): v for k, v in theorems.items()}
    title_tex = expand(title_tex or '', macros)

    w, tw, blocks = _walk(body, title_tex, theorems)
    longest = max((len(x['v']) for b in blocks for x in b['segments'] if x['k'] == 'm'), default=0)
    repair = None
    if longest > MATH_REPAIR_ABOVE:              # a math object ran away: TeX-style recovery
        body2, lifted, fixes = repair_math(body)
        w2, tw2, blocks2 = _walk(body2, title_tex, theorems, lifted)
        longest2 = max((len(x['v']) for b in blocks2 for x in b['segments'] if x['k'] == 'm'),
                       default=0)
        repair = {'fixes': fixes, 'lifted': len(lifted), 'longest_before': longest, 'longest_after': longest2}
        w, tw, blocks = w2, tw2, blocks2
    thanks = w.thanks + (tw.thanks if tw else [])
    meta = {'source_format': 'latex', 'main': str(main_path), 'n_macros': len(macros),
            'thanks': thanks,
            'theorem_envs': sorted(theorems), 'unknown_macros': w.missing['unknown_macros'],
            'unknown_envs': w.missing['unknown_envs'],
            'inputs_unresolved': len(re.findall(r'\\(?:input|include)\s*\{', full)),
            'switches': switches, 'drawings_cut': drawings, 'math_repair': repair}
    return meta, blocks

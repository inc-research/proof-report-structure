"""Shared field construction for H (symbol entropy) and S (spectral entropy).

One FieldCalculator computes both fields over a token window, with the map
from token to symbol injected. The syntactic channel uses the POS alphabet;
later channels reuse this construction with a different map, so channels
differ only in the alphabet.

Phase 1 extracted this from gs_core_stage1.py at commit 6f9b437 and
reproduced it bit for bit. Phase 2a changes it one gated step at a time
(phase2a_gate_report.md, tools/phase2a_gates.py). Current configuration:

    symbols     = LEGACY_POS_SYMBOLS   (11 tags; PUNCT is outside the alphabet)
    punctuation = 'spacer_only'
    centering   = 'none'
    spectral    = 'adjacency_trace'
    scaling     = 'none'               (H = Shannon entropy in bits; the legacy
                                        x 11 was dropped in Phase 2a)

Punctuation handling is a parameter of the shared construction, so every
channel applies the same rule to both H and S. Under 'spacer_only' an
out-of-alphabet position (PUNCT, for the POS alphabet) keeps its place in
the window but is not a symbol:
  * H is the entropy of the in-alphabet symbols alone, so its probabilities
    sum to 1. Before Phase 2a the denominator counted punctuation while the
    sum skipped it (reproduction_report.md, finding 1).
  * S skips it as a co-occurrence symbol but keeps its position, so it still
    occupies distance inside co_window (finding 2, unchanged).
'excluded' (drop punctuation before windowing) and 'symbol' (a twelfth
symbol) both change S's construction, so they wait for Phase 2b.

Expressions keep the legacy evaluation order, so whatever a step does not
change stays bit-identical.
"""
# Part of a larger module. Only what this paper's results need is kept here; the kept code is unchanged.
import math
from collections import Counter
from typing import Callable, Hashable, List, Optional, Sequence, Tuple
import numpy as np
from scipy.linalg import eigvalsh
LEGACY_POS_SYMBOLS = ('NOUN', 'PROPN', 'VERB', 'ADJ', 'ADV', 'DET',
                      'PRON', 'ADP', 'CONJ', 'NUM', 'OTHER')
Token = Tuple[str, str]


def pos_alphabet(token: Token) -> str:
    """Legacy syntactic alphabet: the framework POS tag of a (surface, pos) token."""
    return token[1]


def token_role(token: Token) -> str:
    """Role of a (surface, pos) token before any alphabet map: 'symbol', 'spacer' or 'excluded'.

    Shared by every channel, so channels differ only in their alphabet map
    (prototype_spec_recurrence.md §4.3). Punctuation is a spacer: it keeps its
    position but is never a symbol, whatever the alphabet. No token is
    'excluded' (dropped before windowing) until Phase 2b.
    """
    return 'spacer' if token[1] == 'PUNCT' else 'symbol'


def punct_fraction(tokens: Sequence[Token]) -> float:
    """Share of a window's tokens that are punctuation spacers. NaN for an empty window.

    Alphabet-independent. Under the POS alphabet every non-spacer tag is in
    LEGACY_POS_SYMBOLS, so this is 1 - f with f the in-alphabet share: the
    punctuation density of Phase 2a step 6 (phase2a_gate_report.md).
    """
    if not tokens:
        return float('nan')
    return sum(token_role(token) == 'spacer' for token in tokens) / len(tokens)


class FieldCalculator:
    """H and S over a window of symbols produced by an injected alphabet map.

    Parameters
    ----------
    symbols       : ordered alphabet; defines matrix indices and the order of
                    the entropy sum. Mapped values outside it (including None)
                    are out-of-alphabet.
    alphabet_map  : token -> symbol.
    window_radius : window is tokens [t - r, t + r], clipped at document edges.
    co_window     : co-occurrence distance, in token positions.
    punctuation, centering, spectral, scaling : each accepts only the values
                    in its tuple below; anything else raises NotImplementedError.
    """

    PUNCTUATION = ('spacer_only',)
    CENTERING = ('none',)
    SPECTRAL = ('adjacency_trace',)
    SCALING = ('none',)

    def __init__(self,
                 symbols: Sequence[Hashable],
                 alphabet_map: Callable[[Token], Optional[Hashable]],
                 window_radius: int = 20,
                 co_window: int = 2,
                 punctuation: str = 'spacer_only',
                 centering: str = 'none',
                 spectral: str = 'adjacency_trace',
                 scaling: str = 'none'):
        if punctuation not in self.PUNCTUATION:
            raise NotImplementedError(
                f"punctuation={punctuation!r}: only 'spacer_only' exists; 'excluded' and "
                f"'symbol' change S's construction and wait for Phase 2b")
        if centering not in self.CENTERING:
            raise NotImplementedError(f"centering={centering!r}: only 'none' exists before Phase 3")
        if spectral not in self.SPECTRAL:
            raise NotImplementedError(f"spectral={spectral!r}: only 'adjacency_trace' exists before Phase 2b")
        if scaling not in self.SCALING:
            raise NotImplementedError(f"scaling={scaling!r}: only 'none' exists; the legacy x 11 was dropped in Phase 2a")
        self.symbols = tuple(symbols)
        self.index = {s: i for i, s in enumerate(self.symbols)}
        self.dim = len(self.symbols)
        self.alphabet_map = alphabet_map
        self.window_radius = window_radius
        self.co_window = co_window
        self.punctuation = punctuation
        self.centering = centering
        self.spectral = spectral
        self.scaling = scaling

    # ------------------------------------------------------------------ window

    def window(self, position: int, tokens: Sequence[Token]) -> List[Optional[Hashable]]:
        n = len(tokens)
        start = max(0, position - self.window_radius)
        end = min(n, position + self.window_radius + 1)
        return [self.alphabet_map(token) for token in tokens[start:end]]

    # ----------------------------------------------------------------------- H

    def symbol_entropy_of(self, symbol_seq: Sequence[Optional[Hashable]]) -> float:
        """Shannon entropy (bits) of the in-alphabet symbol frequencies in the window.

        Out-of-alphabet positions are spacers (punctuation='spacer_only'): they
        carry no probability mass, so the probabilities sum to 1. A window with
        no in-alphabet symbol has H = 0.
        """
        counts = Counter(s for s in symbol_seq if s in self.index)
        total = sum(counts.values())
        if total == 0:
            return 0.0
        probs = [counts.get(s, 0) / total for s in self.symbols]
        if abs(math.fsum(probs) - 1.0) > 1e-12:
            raise AssertionError(f'symbol probabilities sum to {math.fsum(probs)!r}, not 1')
        entropy = -sum(p * math.log2(p) for p in probs if p > 0)
        # A single symbol with p = 1 sums to 0.0, which negates to -0.0.
        return entropy if entropy != 0.0 else 0.0

    def symbol_entropy(self, position: int, tokens: Sequence[Token]) -> float:
        return self.symbol_entropy_of(self.window(position, tokens))

    # ----------------------------------------------------------------------- S

    def cooccurrence_density(self, symbol_seq: Sequence[Optional[Hashable]]) -> np.ndarray:
        """Symmetrised co-occurrence counts + 1e-8 I, normalised to unit trace."""
        M = np.zeros((self.dim, self.dim))
        for idx, symbol in enumerate(symbol_seq):
            if symbol not in self.index:
                continue
            i = self.index[symbol]
            start = max(0, idx - self.co_window)
            end = min(len(symbol_seq), idx + self.co_window + 1)
            for jdx in range(start, end):
                if jdx == idx:
                    continue
                neighbour = symbol_seq[jdx]
                if neighbour in self.index:
                    j = self.index[neighbour]
                    M[i, j] += 1

        M = (M + M.T) / 2
        M += np.eye(self.dim) * 1e-8
        trace = np.trace(M)
        if trace > 0:
            M = M / trace
        return M

    @staticmethod
    def spectral_entropy(density_matrix: np.ndarray) -> float:
        """-sum(λ log2 λ), in bits, over eigenvalues clipped at 1e-12 and renormalised.

        Natural log before Phase 2a. The clipping is untouched; it goes with the
        Laplacian construction in Phase 2b.
        """
        eigenvalues = eigvalsh(density_matrix)
        eigenvalues = np.maximum(eigenvalues, 1e-12)
        eigenvalues = eigenvalues / eigenvalues.sum()
        entropy = -np.sum(eigenvalues * np.log2(eigenvalues + 1e-12))
        return float(entropy)

    def spectral_entropy_at(self, position: int, tokens: Sequence[Token]) -> float:
        symbol_seq = self.window(position, tokens)
        if len(symbol_seq) < 3:
            return 0.0
        return self.spectral_entropy(self.cooccurrence_density(symbol_seq))

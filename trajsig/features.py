"""Count matrices: unigram counts and bigram ("transition") counts, the 'contexts' for NMF."""
import numpy as np

from .actions import TOKENS

IDX = {t: i for i, t in enumerate(TOKENS)}
START = "START"
BIGRAMS = [(a, b) for a in [START] + TOKENS for b in TOKENS]
BIDX = {bg: i for i, bg in enumerate(BIGRAMS)}


def unigram_counts(tokens):
    v = np.zeros(len(TOKENS))
    for t in tokens:
        v[IDX[t]] += 1
    return v


def bigram_counts(tokens):
    v = np.zeros(len(BIGRAMS))
    prev = START
    for t in tokens:
        v[BIDX[(prev, t)]] += 1
        prev = t
    return v


def to_proportions(m):
    m = np.asarray(m, dtype=float)
    s = m.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return m / s

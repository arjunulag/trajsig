import numpy as np

from trajsig.features import BIGRAMS, bigram_counts, to_proportions, unigram_counts
from trajsig.predict import grouped_auroc
from trajsig.signatures import cosine_match, fit_nmf


def test_counts_sum_to_length():
    toks = ["VIEW_DIR", "VIEW_FILE", "EDIT", "EDIT", "FINISH"]
    assert unigram_counts(toks).sum() == 5
    b = bigram_counts(toks)
    assert b.sum() == 5
    assert b[BIGRAMS.index(("EDIT", "EDIT"))] == 1
    assert b[BIGRAMS.index(("START", "VIEW_DIR"))] == 1


def test_proportions_rows_sum_to_one_and_zero_rows_ok():
    P = to_proportions(np.array([[1, 3], [0, 0]]))
    assert np.allclose(P[0], [0.25, 0.75])
    assert np.allclose(P[1], [0, 0])


def test_nmf_recovers_planted_signatures():
    rng = np.random.default_rng(1)
    H = np.zeros((3, 30))
    H[0, :10] = 1; H[1, 10:20] = 1; H[2, 20:] = 1
    H /= H.sum(axis=1, keepdims=True)
    W = rng.gamma(1.0, 1.0, size=(300, 3))
    X = W @ H
    _, Hhat, _ = fit_nmf(X, 3)
    assert cosine_match(H, Hhat) > 0.99


def test_grouped_auroc_detects_signal_and_not_noise():
    rng = np.random.default_rng(0)
    n = 600
    groups = np.repeat(np.arange(120), 5)
    y = rng.integers(0, 2, n)
    X_sig = np.c_[y + rng.normal(0, 0.5, n)]
    X_noise = rng.normal(size=(n, 1))
    assert grouped_auroc(X_sig, y, groups)[0] > 0.8
    assert 0.4 < grouped_auroc(X_noise, y, groups)[0] < 0.6

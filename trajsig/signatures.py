"""NMF behavior signatures, picked the same way as mutational signatures: by fit and stability."""
import numpy as np
from sklearn.decomposition import NMF


def fit_nmf(X, k, seed=0):
    model = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=2000, tol=1e-5)
    W = model.fit_transform(X)
    H = model.components_
    # scale so each signature sums to 1; push scale into exposures
    s = H.sum(axis=1, keepdims=True)
    s[s == 0] = 1.0
    return W * s.T, H / s, model.reconstruction_err_


def cosine_match(H1, H2):
    """Mean best-match cosine similarity between two sets of signatures (greedy, one-to-one)."""
    A = H1 / np.linalg.norm(H1, axis=1, keepdims=True)
    B = H2 / np.linalg.norm(H2, axis=1, keepdims=True)
    S = A @ B.T
    used, sims = set(), []
    for i in np.argsort(-S.max(axis=1)):
        order = [j for j in np.argsort(-S[i]) if j not in used]
        j = order[0]
        used.add(j)
        sims.append(S[i, j])
    return float(np.mean(sims))


def stability(X, k, n_boot=10, seed=0):
    """Fit on bootstrap resamples, compare each to the full-data fit. Returns mean cosine."""
    rng = np.random.default_rng(seed)
    _, H_ref, _ = fit_nmf(X, k, seed=seed)
    sims = []
    for b in range(n_boot):
        idx = rng.integers(0, X.shape[0], X.shape[0])
        _, Hb, _ = fit_nmf(X[idx], k, seed=seed + b + 1)
        sims.append(cosine_match(H_ref, Hb))
    return float(np.mean(sims)), float(np.min(sims))


def nmf_split_transform(k, seed=0):
    """For cross-validation: fit NMF on the training fold only, then project the test fold."""
    def _t(Xtr, Xte):
        model = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=2000, tol=1e-5)
        Wtr = model.fit_transform(Xtr[:, :-1])
        Wte = model.transform(Xte[:, :-1])
        def norm(W):
            s = W.sum(axis=1, keepdims=True); s[s == 0] = 1.0
            return W / s
        # last column is passed through untouched (log length)
        return np.c_[norm(Wtr), Xtr[:, -1]], np.c_[norm(Wte), Xte[:, -1]]
    return _t

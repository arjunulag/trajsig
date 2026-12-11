"""Grouped cross-validation: the same task never appears in both train and test folds."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def grouped_auroc(X, y, groups, n_splits=5, transform=None):
    """transform(X_train, X_test) -> (X_train', X_test') lets NMF be fit on train folds only."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int)
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        Xtr, Xte = X[tr], X[te]
        if transform is not None:
            Xtr, Xte = transform(Xtr, Xte)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
        clf.fit(Xtr, y[tr])
        pred[te] = clf.predict_proba(Xte)[:, 1]
    return float(roc_auc_score(y, pred)), pred


def bootstrap_auroc_ci(y, pred, groups, n=1000, seed=0):
    """95% CI by resampling tasks (not trajectories)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y).astype(int)
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    by = {g: np.where(groups == g)[0] for g in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq))
        idx = np.concatenate([by[g] for g in pick])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], pred[idx]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))

"""Checks that look at the data and the split. The checks that run the pipeline are in gate.py."""

import numpy as np
import pandas as pd

QUERY = 600  # rows compared with the whole training part


def numeric_matrix(X):
    """Standardised numbers; categories with few levels become 0/1 columns."""
    parts = []
    for name in X.columns:
        col = X[name]
        if pd.api.types.is_numeric_dtype(col):
            v = col.to_numpy(dtype=float, na_value=np.nan)
            v = np.where(np.isfinite(v), v, np.nan)
            if np.isnan(v).all():
                continue
            v = np.where(np.isnan(v), np.nanmedian(v), v)
            sd = v.std()
            if sd > 0:
                parts.append(((v - v.mean()) / sd)[:, None])
        elif col.nunique() <= 20:
            parts.append(pd.get_dummies(col).to_numpy(float))
    return np.hstack(parts).astype(np.float32) if parts else np.zeros((len(X), 0), np.float32)


def distances(A, B):
    d = (A**2).sum(1)[:, None] + (B**2).sum(1)[None] - 2 * A @ B.T
    # Rounding leaves tiny positive values for equal rows.
    return np.sqrt(np.where(d < 1e-5 * max(1, A.shape[1]), 0, d))


def neighbours(X, train, test, groups, seed=0):
    """How close test rows are to training rows, against how close rows of different groups normally are."""
    M = numeric_matrix(X)
    if M.shape[1] == 0 or len(train) < 20 or len(test) == 0:
        return None
    rng = np.random.default_rng(seed)
    q = rng.choice(test, min(QUERY, len(test)), replace=False)
    r = rng.choice(train, min(QUERY, len(train)), replace=False)
    d_test = distances(M[q], M[train])
    d_ref = distances(M[r], M[train])
    d_ref[groups[r][:, None] == groups[train][None]] = np.inf

    def summary(d, who):
        part = np.partition(d, 4, axis=1)
        nearest, fifth = part[:, :5].min(1), part[:, 4]
        ok = np.isfinite(fifth)
        ratio = np.where(fifth[ok] > 0, nearest[ok] / np.where(fifth[ok] > 0, fifth[ok], 1), 0)
        return ratio, pd.Series(nearest[ok]).groupby(who[ok]).median().median() if ok.any() else np.nan

    ratio_test, near_test = summary(d_test, groups[q])
    ratio_ref, near_ref = summary(d_ref, groups[r])
    return {
        "ratio_test": ratio_test,
        "ratio_ref": ratio_ref,
        "familiar": float(near_test / near_ref) if near_ref and np.isfinite(near_ref) else float("nan"),
    }


def exact_copies(X, train, test, groups):
    """Share of test rows that also occur in training, and the same share between different training groups."""
    h = pd.util.hash_pandas_object(X, index=False).to_numpy()
    in_train = np.isin(h[test], h[train])
    t = pd.DataFrame({"h": h[train], "g": groups[train]}).drop_duplicates()
    shared = t.groupby("h")["g"].nunique()
    natural = np.isin(h[train], shared.index[shared > 1])
    return float(in_train.mean()), float(natural.mean())


def single_feature_auc(X, y, folds, weight, auc):
    """AUC on unseen groups when only one column is used, through 20 bins learned on the other groups."""
    out = {}
    for name in X.columns:
        col = X[name]
        numeric = pd.api.types.is_numeric_dtype(col)
        v = col.to_numpy(dtype=float, na_value=np.nan) if numeric else pd.factorize(col)[0]
        score = np.full(len(y), np.nan)
        for train, test in folds:
            if numeric:
                seen = v[train][np.isfinite(v[train])]
                if len(seen) == 0:
                    continue
                edges = np.unique(np.quantile(seen, np.linspace(0, 1, 21)[1:-1]))
                code = np.where(np.isfinite(v), np.searchsorted(edges, v, side="right") + 1, 0)
                size = len(edges) + 2
            else:
                code, size = v + 1, v.max() + 2
            base = y[train].mean()
            n = np.bincount(code[train], minlength=size)
            s = np.bincount(code[train], weights=y[train], minlength=size)
            score[test] = ((s + base) / (n + 1))[code[test]]
        ok = np.isfinite(score)
        out[name] = float(auc(y[ok], score[ok], weight[ok])) if ok.any() else 0.5
    return pd.Series(out).fillna(0.5).sort_values(ascending=False)

"""Weighted AUC and error rates, with intervals from resampling whole groups."""

import numpy as np


def auc(y, score, weight=None):
    """ROC AUC. `weight` may be (n,) or (draws, n); ties count half."""
    y = np.asarray(y).astype(bool)
    score = np.asarray(score, float)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, float)
    order = np.argsort(score, kind="stable")
    s, y, w = score[order], y[order], w[..., order]
    starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos = np.add.reduceat(w * y, starts, axis=-1)
    neg = np.add.reduceat(w * ~y, starts, axis=-1)
    below = np.cumsum(neg, axis=-1) - neg
    total = pos.sum(-1) * neg.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, (pos * (below + neg / 2)).sum(-1) / total, np.nan)


class GroupBootstrap:
    """Resample whole groups. Every group carries the same total weight, whatever its number of rows."""

    def __init__(self, groups, draws=1000, seed=0):
        _, self.code = np.unique(np.asarray(groups).astype(str), return_inverse=True)
        self.size = np.bincount(self.code)
        n = len(self.size)
        self.base = 1.0 / self.size[self.code]
        self.counts = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)

    def _each(self, stat):
        step = max(1, int(4e6 // len(self.code)))
        parts = [stat(self.counts[i : i + step][:, self.code] * self.base) for i in range(0, len(self.counts), step)]
        return np.concatenate(parts)

    def interval(self, stat):
        """`stat` maps weights of shape (..., rows) to values of shape (...). Returns value, low, high."""
        draws = self._each(stat)
        draws = draws[np.isfinite(draws)]
        value = float(stat(self.base))
        if len(draws) < 20:
            return value, float("nan"), float("nan")
        low, high = np.percentile(draws, [2.5, 97.5])
        return value, float(low), float(high)


def rate(mask, hit):
    """Weighted share of `hit` among the rows in `mask`, as a statistic for GroupBootstrap."""
    mask, hit = np.asarray(mask, float), np.asarray(hit, float)

    def stat(w):
        total = (w * mask).sum(-1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(total > 0, (w * mask * hit).sum(-1) / total, np.nan)

    return stat

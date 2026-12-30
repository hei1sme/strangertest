"""The acceptance test: four checks, one verdict."""

import random
import warnings
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .leaks import exact_copies, neighbours, single_feature_auc
from .metrics import GroupBootstrap, auc, rate

ACCEPT, FIX, REJECT, UNSURE = "accept", "fix first", "reject", "not enough evidence"


@dataclass(frozen=True)
class Settings:
    """Thresholds of the checks. They were chosen on the development data only (docs/protocol.md)."""

    copy_ratio: float = 0.2  # nearest / fifth-nearest training distance below this counts as a copy
    copy_share: float = 0.02  # share of copies above what is normal between groups
    familiar: float = 0.6  # test-to-train distance over normal distance between groups
    reveal_auc: float = 0.95  # one column alone reaches this AUC on unseen groups
    reveal_gap: float = 0.05  # and the next column is this much worse
    noise_factor: float = 3.0  # re-run differences must exceed ordinary run-to-run noise by this factor
    min_groups: int = 8
    min_class_groups: int = 5
    worse_than_simple: float = 0.01
    draws: int = 1000
    folds: int = 5


@dataclass
class Finding:
    code: str
    title: str
    detail: str


@dataclass
class Result:
    verdict: str
    reasons: list[str]
    findings: list[Finding]
    notes: list[str]
    required: float
    own: dict = field(default_factory=dict)
    unseen: dict = field(default_factory=dict)
    simple: dict = field(default_factory=dict)
    alarms: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    per_group: list = field(default_factory=list)
    scores: pd.DataFrame | None = field(default=None, repr=False)  # one row per held-out item

    def to_dict(self):
        return {k: v for k, v in asdict(self).items() if k != "scores"}


def _scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, list(model.classes_).index(1)]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


class _Runner:
    """Runs the pipeline as a black box: rows in, scores for the test rows out."""

    def __init__(self, pipeline, data, target, features):
        self.pipeline, self.data, self.target, self.features = pipeline, data, target, features
        self.is_estimator = hasattr(pipeline, "fit")

    def __call__(self, train, test, labels=None):
        """`labels` replaces the target for this run. The pipeline never receives other rows than these."""
        train, test = np.asarray(train), np.asarray(test)
        part = self.data.iloc[np.r_[train, test]].reset_index(drop=True)
        if labels is not None:
            part[self.target] = np.asarray(labels)[np.r_[train, test]]
        a, b = np.arange(len(train)), np.arange(len(train), len(part))
        random.seed(0)
        np.random.seed(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if self.is_estimator:
                model = clone(self.pipeline)
                model.fit(part.loc[a, self.features], part.loc[a, self.target].to_numpy())
                out = _scores(model, part.loc[b, self.features])
            else:
                out = self.pipeline(part, a, b)
        out = np.asarray(out, float).ravel()
        if out.shape != (len(test),) or not np.isfinite(out).all():
            raise ValueError("The pipeline must return one finite score for every test row.")
        return out


def _simple(X):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and X[c].notna().any()]
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() <= 50]
    return make_pipeline(
        make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
            (OneHotEncoder(handle_unknown="ignore"), cat),
        ),
        LogisticRegression(max_iter=300),
    )


def group_folds(y, groups, ordered, n_folds):
    """Whole groups held out. Ordered groups are tested only by models trained on earlier groups."""
    names = np.unique(groups)
    if ordered:
        pairs = [(np.flatnonzero(groups < g), np.flatnonzero(groups == g)) for g in names[2:]]
    else:
        k = min(n_folds, len(names))
        if k < 2:
            return []
        split = StratifiedGroupKFold(k, shuffle=True, random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pairs = list(split.split(np.zeros(len(y)), y, groups))
    return [(a, b) for a, b in pairs if len(b) and len(np.unique(y[a])) == 2]


def _split_checks(X, y, groups, train, test, s, add, evidence):
    shared = np.intersect1d(groups[train], groups[test])
    evidence["shared_groups"] = len(shared)
    if len(shared):
        names = ", ".join(map(str, shared[:3]))
        add("group_overlap", "The same groups are in training and test",
            f"{len(shared)} of {len(np.unique(groups[test]))} test groups are also in training (for example {names}). "
            "The reported score does not describe new groups.")
    exact, natural = exact_copies(X, train, test, groups)
    near = neighbours(X, train, test, groups)
    evidence |= {"exact_copies": exact, "exact_copies_normal": natural}
    share = exact - natural
    if near:
        copies, normal = ((near[k] < s.copy_ratio).mean() for k in ("ratio_test", "ratio_ref"))
        evidence |= {"near_copies": float(copies), "near_copies_normal": float(normal), "familiar": near["familiar"]}
        share = max(share, copies - normal)
    if share > s.copy_share:
        add("duplicates", "Test rows are copies of training rows",
            f"{exact:.1%} of test rows are exact copies"
            + (f" and {copies:.1%} are exact or near copies ({normal:.1%} is normal here)" if near else "")
            + ". The pipeline may have seen the answers.")
    if near and not len(shared) and near["familiar"] < s.familiar:
        add("familiar_rows", "Test rows look like rows of the training groups",
            f"Their distance to training rows is {near['familiar']:.2f} times the normal distance between groups. "
            "Check whether some groups appear under two names.")


def _reveal_check(X, y, folds, weight, s, add, evidence):
    alone = single_feature_auc(X, y, folds, weight, auc)
    evidence["best_columns"] = [[str(k), round(v, 4)] for k, v in alone.head(5).items()]
    for k in range(1, min(3, len(alone) - 1) + 1):
        if alone.iloc[k - 1] >= s.reveal_auc and alone.iloc[k - 1] - alone.iloc[k] >= s.reveal_gap:
            names = ", ".join(f"`{c}`" for c in alone.index[:k])
            add("revealing_feature", "A column almost gives the answer away",
                f"{names} alone reaches AUC {alone.iloc[k - 1]:.3f} on unseen groups; the next column reaches "
                f"{alone.iloc[k]:.3f}. Confirm that it is known before the outcome.")
            return


def _rerun_checks(run, y, train, test, s, add, evidence):
    """Change something that must not matter, or must matter, and run the pipeline again."""
    rng = np.random.default_rng(1)
    first = run(train, test)
    scale = max(first.std(), 1e-9)
    noise = np.abs(run(train, test) - first).mean() / scale
    limit = max(1e-6, s.noise_factor * noise)

    shuffled, flipped, untaught = y.copy(), y.copy(), y.copy()
    shuffled[test] = rng.permutation(y[test])
    flipped[test] = 1 - y[test]
    untaught[train] = rng.permutation(y[train])
    hidden = run(train, test, shuffled)
    label_move = max(np.abs(hidden - first).mean(), np.abs(run(train, test, flipped) - first).mean()) / scale
    keep = np.sort(rng.permutation(len(test))[: max(1, len(test) // 2)])
    row_move = np.abs(run(train, test[keep]) - first[keep]).mean() / scale
    learn_move = np.abs(run(train, test, untaught) - first).mean() / scale

    evidence |= {"rerun_noise": noise, "label_move": label_move, "row_move": row_move, "learn_move": learn_move}
    own = {"auc": float(auc(y[test], first)), "rows": len(test)}
    if label_move > limit:
        own["auc_labels_hidden"] = float(auc(y[test], hidden))
        add("test_labels_used", "The pipeline uses the test labels",
            f"Predictions changed when only the test labels were changed. The AUC is {own['auc']:.3f} as handed over "
            f"and {own['auc_labels_hidden']:.3f} with shuffled test labels.")
    if row_move > limit:
        add("test_rows_used", "A prediction depends on the other test rows",
            f"With half of the test rows removed, the rest moved by {row_move:.2g} standard deviations on average. "
            "Something is fitted on test data.")
    if learn_move <= 1e-6:
        add("ignores_training", "The pipeline does not learn from the data it is given",
            "Shuffled training labels gave the same predictions. The model was probably fitted before, on data we "
            "cannot see, so it cannot be tested on unseen groups.")
    return own, first


def check(pipeline, data, target, group, *, split=None, required=0.9, ordered=False, threshold=0.5,
          base_rate=0.01, max_false_alarms=None, trusted=(), settings=None):
    """Run the four checks.

    pipeline: a scikit-learn estimator, or a function (data, train, test) -> scores for the test rows.
    data: one row per item, with the target (0/1) and the group column.
    split: column with "train" and "test", the split behind the reported score.
        Without it, copies and shared groups are not checked.
    max_false_alarms: limit per 1,000 items at `base_rate`. trusted: columns confirmed to be known before the outcome.
    """
    s = settings or Settings()
    data = data.reset_index(drop=True)
    for name in [target, group] + ([split] if split else []) + list(trusted):
        if name not in data.columns:
            raise ValueError(f"Column {name!r} is not in the data.")
    if data[group].isna().any():
        raise ValueError(f"The group column {group!r} has missing values.")
    if set(pd.unique(data[target])) - {0, 1} or data[target].nunique() != 2:
        raise ValueError(f"The target {target!r} must contain 0 and 1, both at least once.")
    data[target] = data[target].astype(int)
    y = data[target].to_numpy()
    raw_groups = data[group].to_numpy()
    groups = raw_groups if ordered and pd.api.types.is_numeric_dtype(data[group]) else raw_groups.astype(str)
    features = [c for c in data.columns if c not in (target, group, split)]
    if not features:
        raise ValueError("No feature columns are left.")
    X = data[features]
    run = _Runner(pipeline, data.drop(columns=[split]) if split else data, target, features)

    findings, notes, evidence, own = [], [], {}, {}

    def add(code, title, detail):
        findings.append(Finding(code, title, detail))

    if split:
        kind = data[split].astype(str).str.lower()
        if set(kind) != {"train", "test"}:
            raise ValueError(f"The split column {split!r} must contain only 'train' and 'test'.")
        train, test = np.flatnonzero(kind == "train"), np.flatnonzero(kind == "test")
        _split_checks(X, y, groups, train, test, s, add, evidence)
        own, own_scores = _rerun_checks(run, y, train, test, s, add, evidence)
    else:
        notes.append("No split was given, so copies and shared groups were not checked.")

    folds = group_folds(y, groups, ordered, s.folds)
    if not folds:
        reason = "There are not enough groups to hold any out."
        return Result(FIX if findings else UNSURE, [f.title for f in findings] or [reason], findings, notes + [reason],
                      required, own, evidence=evidence)
    if not split:
        _rerun_checks(run, y, *folds[-1], s, add, evidence)
    tested = np.concatenate([b for _, b in folds])
    weight = 1.0 / pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    usable = X.drop(columns=list(trusted))
    if usable.shape[1] > 1:
        _reveal_check(usable, y, folds, weight, s, add, evidence)

    # Unseen groups, with the labels of the held-out rows shuffled so that they cannot help.
    rng = np.random.default_rng(2)
    score, simple = np.full(len(y), np.nan), np.full(len(y), np.nan)
    baseline = _Runner(_simple(X), data, target, features)
    for a, b in folds:
        blind = y.copy()
        blind[b] = rng.permutation(y[b])
        score[b] = run(a, b, blind)
        simple[b] = baseline(a, b, blind)
    yt, gt, st, bt = y[tested], groups[tested], score[tested], simple[tested]
    boot = GroupBootstrap(gt, s.draws)
    value, low, high = boot.interval(lambda w: auc(yt, st, w))
    n_groups, n_pos, n_neg = (len(np.unique(g)) for g in (gt, gt[yt == 1], gt[yt == 0]))
    unseen = {"auc": value, "low": low, "high": high, "groups": n_groups, "groups_with_positives": n_pos,
              "groups_with_negatives": n_neg, "rows": len(tested)}
    base_value, base_low, base_high = boot.interval(lambda w: auc(yt, bt, w))
    gain, gain_low, gain_high = boot.interval(lambda w: auc(yt, st, w) - auc(yt, bt, w))
    simple_out = {"auc": base_value, "low": base_low, "high": base_high,
                  "gain": gain, "gain_low": gain_low, "gain_high": gain_high}

    # False alarms at the model's own threshold.
    fired = st >= threshold
    fpr, fpr_low, fpr_high = boot.interval(rate(yt == 0, fired))
    tpr, tpr_low, tpr_high = boot.interval(rate(yt == 1, fired))
    if fpr == 0:
        fpr_high = min(1.0, 3 / max(1, (yt == 0).sum()))  # rule of three; optimistic, as rows are not independent
    per_1000 = 1000 * (1 - base_rate)
    hits = base_rate * tpr
    alarms = {"threshold": threshold, "base_rate": base_rate, "limit": max_false_alarms,
              "false_per_1000": per_1000 * fpr, "low": per_1000 * fpr_low, "high": per_1000 * fpr_high,
              "recall": tpr, "recall_low": tpr_low, "recall_high": tpr_high,
              "real_share": hits / (hits + (1 - base_rate) * fpr) if hits + fpr > 0 else float("nan")}
    if split:
        negative = y[test] == 0
        if negative.any():
            alarms["own_false_per_1000"] = per_1000 * float((own_scores[negative] >= threshold).mean())
    if fired.all() or not fired.any():
        notes.append(f"At threshold {threshold} the model raises {'every' if fired.all() else 'no'} alarm. "
                     "Check that the scores and the threshold use the same scale.")

    per_group = []
    for g in np.unique(gt):
        m = gt == g
        neg, pos = m & (yt == 0), m & (yt == 1)
        per_group.append({
            "group": str(g), "rows": int(m.sum()), "positives": int(pos.sum()),
            "false_alarm_rate": float(fired[neg].mean()) if neg.any() else None,
            "recall": float(fired[pos].mean()) if pos.any() else None,
        })

    enough = n_groups >= s.min_groups and min(n_pos, n_neg) >= s.min_class_groups and np.isfinite(low)
    text = f"AUC on unseen groups is {value:.3f} (95% interval {low:.3f} to {high:.3f}); {required:.2f} is required."
    if enough and high < required:
        verdict, reasons = REJECT, [text] + [f.title + "." for f in findings]
    elif findings:
        verdict, reasons = FIX, [f.title + "." for f in findings] + [text]
    elif not enough:
        verdict = UNSURE
        reasons = [f"Only {n_groups} groups were tested ({n_pos} with positives, {n_neg} with negatives).", text]
    elif low < required:
        verdict, reasons = UNSURE, [text + " The interval contains the requirement."]
    else:
        reasons = []
        if gain_high < -s.worse_than_simple:
            reasons.append(f"Logistic regression is clearly better on unseen groups (AUC {base_value:.3f}).")
        if max_false_alarms is not None and alarms["low"] > max_false_alarms:
            reasons.append(f"{alarms['false_per_1000']:.0f} false alarms per 1,000 items; the limit is "
                           f"{max_false_alarms:g}.")
        verdict = FIX if reasons else ACCEPT
        reasons.append(text)
    if gain_low <= 0 and enough:
        notes.append(f"Not shown to be better than logistic regression on unseen groups (difference {gain:+.3f}, "
                     f"{gain_low:+.3f} to {gain_high:+.3f}).")
    evidence = {k: float(v) if isinstance(v, np.floating) else v for k, v in evidence.items()}
    return Result(verdict, reasons, findings, notes, required, own, unseen, simple_out, alarms, evidence, per_group,
                  pd.DataFrame({"row": tested, "group": gt, "label": yt, "score": st, "simple": bt}))

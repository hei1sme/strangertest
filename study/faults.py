"""Clean pipelines and the faults planted into them (docs/protocol.md)."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = {
    "logistic": lambda: LogisticRegression(max_iter=300),
    "forest": lambda: RandomForestClassifier(100, random_state=0),
    "neighbours": lambda: KNeighborsClassifier(5),
    "bayes": lambda: GaussianNB(),
    "boosting": lambda: HistGradientBoostingClassifier(random_state=0),
}


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), MODELS[model]())


def fit_score(model, A, y, B):
    return pipe(model).fit(A, y).predict_proba(B)[:, 1]


def group_split(frame, ordered, seed=0):
    names = np.unique(frame["group"])
    k = max(2, round(len(names) / 4))
    held = names[-k:] if ordered else np.random.default_rng(seed).permutation(names)[:k]
    return np.where(frame["group"].isin(held), "test", "train")


def row_split(frame, seed=0):
    return np.where(np.random.default_rng(seed).random(len(frame)) < 0.25, "test", "train")


# Faults in the data. Each takes a clean table and returns a faulty one.


def _copy_rows(d, features, rng, noise):
    test, train = np.flatnonzero(d.split == "test"), np.flatnonzero(d.split == "train")
    pick = rng.choice(test, len(test) // 10, replace=False)
    copy = d.iloc[pick].copy()
    # The copies carry the name of a training group, so that only their content gives them away.
    copy["group"] = d["group"].to_numpy()[rng.choice(train, len(pick))]
    copy["split"] = "train"
    if noise:
        copy[features] += rng.normal(size=(len(pick), len(features))) * noise * d[features].std().to_numpy()
    return type(d)(np.r_[d.to_numpy(object), copy.to_numpy(object)], columns=d.columns).astype(d.dtypes)


def exact_duplicates(d, features, rng):
    return _copy_rows(d, features, rng, 0)


def near_duplicates(d, features, rng):
    return _copy_rows(d, features, rng, 0.01)


def random_row_split(d, features, rng):
    return d.assign(split=row_split(d))


def label_copy(d, features, rng):
    return d.assign(status=np.where(rng.random(len(d)) < 0.02, 1 - d.y, d.y).astype(float))


def late_measurement(d, features, rng):
    return d.assign(followup=d.y + rng.normal(0, 0.4, len(d)))


def label_in_sum(d, features, rng):
    a = rng.normal(0, 3, len(d))
    return d.assign(part_a=a, part_b=d.y - a + rng.normal(0, 0.1, len(d)))


def row_number(d, features, rng):
    order = np.lexsort((rng.random(len(d)), d.y))
    rank = np.empty(len(d))
    rank[order] = np.arange(len(d))
    return d.assign(row_id=rank)


def renamed_groups(d, features, rng):
    split = row_split(d)
    if np.issubdtype(d["group"].dtype, np.number):
        return d.assign(split=split, group=d["group"] * 10 + (split == "test"))
    return d.assign(split=split, group=d["group"].astype(str) + np.where(split == "test", "b", "a"))


def add_site(d, features, rng):
    return d.assign(site=[f"site{i}" for i in rng.integers(0, len(d) // 5, len(d))])


# Pipelines written as functions. `leak` decides whether they look at the test rows they should not use.


def _xy(d, features, train, test):
    X = SimpleImputer(strategy="median").fit(d.loc[train, features]).transform(d[features])
    return X, d["y"].to_numpy(), X[train], X[test]


def scaling(model, features, leak):
    def run(d, train, test):
        fit_on = np.r_[train, test] if leak else train
        prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(d.loc[fit_on, features])
        X = prep.transform(d[features])
        return MODELS[model]().fit(X[train], d["y"].to_numpy()[train]).predict_proba(X[test])[:, 1]
    return run


def selection(model, features, leak):
    def run(d, train, test):
        X, y, A, B = _xy(d, features, train, test)
        rows = np.r_[train, test] if leak else train
        with np.errstate(all="ignore"):
            best = np.argsort(-np.nan_to_num(f_classif(X[rows], y[rows])[0]))[:10]
        return fit_score(model, A[:, best], y[train], B[:, best])
    return run


def oversampling(model, features, leak):
    def run(d, train, test):
        X, y, A, B = _xy(d, features, train, test)
        rng, rows = np.random.default_rng(0), np.r_[train, test] if leak else train
        new, label = [], []
        for c in (0, 1):
            pool = rows[y[rows] == c]
            i, j = rng.choice(pool, (2, len(rows) // 4))
            t = rng.random((len(i), 1)) * 0.5
            new.append(X[i] * (1 - t) + X[j] * t)
            label.append(np.full(len(i), c))
        return fit_score(model, np.vstack([A, *new]), np.r_[y[train], *label], B)
    return run


def target_encoding(model, features, leak):
    def run(d, train, test):
        X, y, A, B = _xy(d, features, train, test)
        rows = np.r_[train, test] if leak else train
        means = d.loc[rows].groupby("site")["y"].mean()
        code = d["site"].map(means).fillna(y[rows].mean()).to_numpy()[:, None]
        return fit_score(model, np.hstack([A, code[train]]), y[train], np.hstack([B, code[test]]))
    return run


def choice_on_test(model, features, leak):
    def options():
        if model == "logistic":
            return [LogisticRegression(C=c, max_iter=300) for c in (1e-4, 1e-3, 1e-2, 1e-1, 1, 10)]
        return [RandomForestClassifier(60, max_depth=m, random_state=r) for m in (2, 6, None) for r in (0, 1)]

    def run(d, train, test):
        X, y, A, B = _xy(d, features, train, test)
        scale = StandardScaler().fit(A)
        tried = [m.fit(scale.transform(A), y[train]).predict_proba(scale.transform(B))[:, 1] for m in options()]
        if len(np.unique(y[test])) < 2:
            return tried[0]
        return max(tried, key=lambda s: roc_auc_score(y[test], s))
    return run


def fitted_before(model, features, frame):
    ready = pipe(model).fit(frame[features], frame["y"])
    return lambda d, train, test: ready.predict_proba(d.loc[test, features])[:, 1]


def unseeded_forest(model, features, leak):
    def run(d, train, test):
        X, y, A, B = _xy(d, features, train, test)
        rng = np.random.default_rng()  # ignores the seed set by the caller
        forest = RandomForestClassifier(100, random_state=int(rng.integers(1 << 30)))
        return forest.fit(A, y[train]).predict_proba(B)[:, 1]
    return run


DATA_FAULTS = {
    "exact_duplicates": (exact_duplicates, {"duplicates"}),
    "random_row_split": (random_row_split, {"group_overlap"}),
    "label_copy": (label_copy, {"revealing_feature"}),
    "near_duplicates": (near_duplicates, {"duplicates"}),
    "late_measurement": (late_measurement, {"revealing_feature"}),
    "label_in_sum": (label_in_sum, {"revealing_feature"}),
    "renamed_groups": (renamed_groups, {"familiar_rows", "duplicates"}),
    "row_number": (row_number, {"revealing_feature"}),
}
CODE_FAULTS = {
    "scaler_on_all_rows": (scaling, {"test_rows_used"}),
    "selection_on_all_labels": (selection, {"test_labels_used"}),
    "target_encoding_all_labels": (target_encoding, {"test_labels_used"}),
    "choice_on_test_labels": (choice_on_test, {"test_labels_used"}),
    "oversampling_before_split": (oversampling, {"test_labels_used", "test_rows_used"}),
    "fitted_before": (None, {"ignores_training"}),
}
EXPECTED = {k: v[1] for k, v in (DATA_FAULTS | CODE_FAULTS).items()}
TUNING_FAULTS = ["exact_duplicates", "random_row_split", "label_copy", "scaler_on_all_rows", "selection_on_all_labels"]
KEPT_FAULTS = [f for f in EXPECTED if f not in TUNING_FAULTS]
TUNING_CLEAN = [f"plain:{m}" for m in MODELS] + ["unseeded_forest:forest"]
KEPT_CLEAN = [f"{k}:{m}" for k in ("clean_selection", "clean_oversampling", "clean_target_encoding")
              for m in ("logistic", "forest")]


def build(frame, features, task, case, model, ordered):
    """Returns (data, pipeline) for one case: a clean pipeline or a planted fault."""
    d = frame[features + ["group"]].assign(y=frame[task])
    d["split"] = group_split(d, ordered)
    rng = np.random.default_rng(7)
    if case == "own_split":  # question 1: an ordinary random row split, nothing else
        return d.assign(split=row_split(d)), pipe(model)
    if case in DATA_FAULTS:
        return DATA_FAULTS[case][0](d, features, rng), pipe(model)
    if case == "plain":
        return d, pipe(model)
    if case == "unseeded_forest":
        return d, unseeded_forest(model, features, False)
    if case == "fitted_before":
        return d, fitted_before(model, features, d)
    leak = not case.startswith("clean_")
    maker = {"clean_selection": selection, "clean_oversampling": oversampling,
             "clean_target_encoding": target_encoding}.get(case) or CODE_FAULTS[case][0]
    if maker is target_encoding:
        d = add_site(d, features, rng)
    return d, maker(model, features, leak)

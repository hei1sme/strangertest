import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from strangertest import Settings, check, report
from strangertest.metrics import GroupBootstrap, auc

FAST = Settings(draws=200)


def table(groups=20, rows=40, signal=2.0, group_effect=0.0, seed=0):
    """Groups of rows with a shared signal, and an optional shortcut that works only inside a group."""
    rng = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), rows)
    y = rng.integers(0, 2, len(g))
    X = rng.normal(size=(len(g), 6)) + rng.normal(size=(groups, 6))[g] * 0.3
    X[:, 0] += signal * y
    X[:, 1] += signal * y * 0.9
    X[:, 2] += group_effect * y * rng.choice([-1, 1], groups)[g]
    d = pd.DataFrame(X, columns=list("abcdef")).assign(device=[f"d{i:02d}" for i in g], y=y)
    d["split"] = np.where(g < groups * 3 // 4, "train", "test")
    return d


def run(d, model=None, **kw):
    return check(model or LogisticRegression(), d, "y", "device", split="split", settings=FAST, **kw)


def codes(result):
    return {f.code for f in result.findings}


def test_auc_matches_sklearn_with_ties_and_weights():
    rng = np.random.default_rng(0)
    y, s, w = rng.integers(0, 2, 300), rng.integers(0, 20, 300), rng.random(300)
    assert auc(y, s) == pytest.approx(roc_auc_score(y, s))
    assert auc(y, s, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w))
    assert auc(y, s, np.stack([w, w * 2])) == pytest.approx([roc_auc_score(y, s, sample_weight=w)] * 2)


def test_groups_count_equally_and_more_rows_do_not_shrink_the_interval():
    g = np.r_[np.zeros(1000), np.arange(1, 10)]
    x = np.r_[np.ones(1000), np.zeros(9)]
    value, low, high = GroupBootstrap(g).interval(lambda w: (w * x).sum(-1) / w.sum(-1))
    assert value == pytest.approx(0.1)
    assert high > 0.2


def test_clean_pipeline_is_accepted():
    r = run(table(), required=0.85)
    assert (r.verdict, r.findings) == ("accept", [])
    json.dumps(r.to_dict())


def test_weak_model_is_rejected_and_borderline_is_not_decided():
    d = table(signal=0.8)
    assert run(d, required=0.95).verdict == "reject"
    middle = run(d, required=0.5).unseen["auc"]
    assert run(d, required=middle).verdict == "not enough evidence"


def test_few_groups_are_not_enough():
    assert run(table(groups=6), required=0.6).verdict == "not enough evidence"


def test_shared_groups():
    d = table()
    d["split"] = np.where(np.arange(len(d)) % 4 == 0, "test", "train")
    r = run(d, required=0.7)
    assert r.verdict == "fix first" and "group_overlap" in codes(r)


@pytest.mark.parametrize("noise", [0, 0.001])
def test_copies(noise):
    d = table()
    copy = d[d.split == "test"].sample(40, random_state=0).assign(split="train", device="d00")
    copy[list("abcdef")] += noise * np.random.default_rng(0).normal(size=(40, 6))
    assert "duplicates" in codes(run(pd.concat([d, copy]), required=0.7))


def test_revealing_column_and_trusted_column():
    d = table()
    d["status"] = d.y.astype(float)
    assert codes(run(d, required=0.7)) == {"revealing_feature"}
    assert run(d, required=0.7, trusted=["status"]).verdict == "accept"


def fit_predict(d, a, b, X=None):
    X = d[list("abcdef")].to_numpy() if X is None else X
    return LogisticRegression().fit(X[a], d.y.to_numpy()[a]).predict_proba(X[b])[:, 1]


def test_pipeline_that_reads_test_labels():
    def leaky(d, a, b):
        X = d[list("abcdef")].to_numpy() + 0.5 * d.y.to_numpy()[:, None]
        return fit_predict(d, a, b, X)

    r = run(table(signal=0.5), leaky, required=0.5)
    assert "test_labels_used" in codes(r)
    assert r.own["auc_labels_hidden"] < r.own["auc"]


def test_pipeline_scaled_on_all_rows():
    def leaky(d, a, b):
        X = d[list("abcdef")]
        return fit_predict(d, a, b, ((X - X.mean()) / X.std()).to_numpy())

    assert codes(run(table(), leaky, required=0.7)) == {"test_rows_used"}


def test_use_of_test_rows_is_found_without_a_split():
    def leaky(d, a, b):
        X = d[list("abcdef")]
        return fit_predict(d, a, b, ((X - X.mean()) / X.std()).to_numpy())

    r = check(leaky, table().drop(columns="split"), "y", "device", required=0.7, settings=FAST)
    assert codes(r) == {"test_rows_used"} and r.own == {}
    assert "not checked" in report.html(r)


def test_model_fitted_before():
    d = table()
    model = LogisticRegression().fit(d[list("abcdef")], d.y)
    r = run(d, lambda x, a, b: model.predict_proba(x.loc[b, list("abcdef")])[:, 1], required=0.7)
    assert "ignores_training" in codes(r)


def test_random_pipeline_is_not_accused():
    def noisy(d, a, b):
        return fit_predict(d, a, b) + np.random.default_rng().normal(0, 0.02, len(b))

    assert codes(run(table(), noisy, required=0.7)) == set()


def test_ordered_groups_use_only_the_past():
    d = table().assign(device=lambda t: t.device.str[1:].astype(int))
    seen = []

    def spy(x, a, b):
        if x.device[b].nunique() == 1:
            seen.append((x.device[a].max(), x.device[b].min()))
        return fit_predict(x, a, b)

    r = check(spy, d, "y", "device", ordered=True, required=0.7, settings=FAST)
    assert r.unseen["groups"] == 18 and all(a < b for a, b in seen)


def test_false_alarm_limit():
    r = run(table(signal=1.8), required=0.7, base_rate=0.01, max_false_alarms=1)
    assert r.verdict == "fix first" and r.alarms["low"] > 1
    assert r.alarms["real_share"] < 0.5


@pytest.mark.parametrize("change", [dict(target="z"), dict(split="a")])
def test_bad_input(change):
    with pytest.raises(ValueError):
        check(LogisticRegression(), table(), **({"target": "y", "group": "device", "split": "split"} | change))

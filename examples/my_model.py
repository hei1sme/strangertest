"""Two ways to hand over a model. Both are used in the README."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

# 1. A scikit-learn estimator. It does not need to be fitted; it will be fitted again for every group.
forest = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(200, random_state=0))


# 2. A function with your own preprocessing. This is the only way to test that preprocessing.
def pipeline(data, train, test):
    """data: a table. train, test: row positions. Returns one score per test row, higher = more likely positive."""
    X = data.drop(columns=["trisomic", "mouse"])
    X = X.fillna(X.median())  # the bug: test rows help to choose the fill values
    model = RandomForestClassifier(200, random_state=0).fit(X.iloc[train], data["trisomic"].iloc[train])
    return model.predict_proba(X.iloc[test])[:, 1]

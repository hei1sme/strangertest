"""The bundled example: does a protein reading tell whether a mouse has the Down syndrome model genotype?

Data: Mice Protein Expression, Higuera, Gardiner and Cios (2015), https://doi.org/10.24432/C50S3Z, CC BY 4.0.
Changed here: identifiers split into mouse and measurement, only the genotype kept as the label.
"""

from importlib.resources import files

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

forest = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(200, random_state=0))


def mice():
    with (files("strangertest") / "mice.csv.gz").open("rb") as f:
        return pd.read_csv(f, compression="gzip")


def cases():
    """The same model twice: tested on random rows, then on other mice."""
    d = mice()
    rng = np.random.default_rng(0)
    held = rng.permutation(d["mouse"].unique())[:18]
    return {
        "random rows": d.assign(split=np.where(rng.random(len(d)) < 0.25, "test", "train")),
        "other mice": d.assign(split=np.where(d["mouse"].isin(held), "test", "train")),
    }

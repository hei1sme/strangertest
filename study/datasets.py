"""Load the three public datasets as one table each: features, `group`, and one 0/1 column per task."""

import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
URL = "https://archive.ics.uci.edu/static/public/"
FILES = {
    "mice": "342/mice+protein+expression.zip",
    "gas": "224/gas+sensor+array+drift+dataset.zip",
    "har": "240/human+activity+recognition+using+smartphones.zip",
}
ORDERED = {"gas"}
FINAL = {"har"}


def archive(name):
    path = RAW / name / "d.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL + FILES[name], path)
    return zipfile.ZipFile(path)


def cap(frame, n):
    """At most n rows per group, chosen at random, original order kept."""
    keep = frame.groupby("group", group_keys=False).sample(frac=1, random_state=0).groupby("group").head(n).index
    return frame.loc[np.sort(keep)].reset_index(drop=True)


def mice():
    d = pd.read_excel(io.BytesIO(archive("mice").read("Data_Cortex_Nuclear.xls")))
    X = d[[c for c in d.columns if c.endswith("_N")]].astype(float)
    tasks = {
        "genotype": d["Genotype"].eq("Ts65Dn"),
        "behaviour": d["Behavior"].eq("C/S"),
        "treatment": d["Treatment"].eq("Memantine"),
    }
    return X, d["MouseID"].astype(str).str.rsplit("_", n=1).str[0], tasks


def gas():
    z, rows, y, g = archive("gas"), [], [], []
    for b in range(1, 11):
        for line in z.read(f"Dataset/batch{b}.dat").decode().splitlines():
            head, *rest = line.split()
            rows.append([float(p.split(":")[1]) for p in rest])
            y.append(int(head.split(";")[0]))
            g.append(b)
    X = pd.DataFrame(rows, columns=[f"s{i:03d}" for i in range(len(rows[0]))])
    names = ["ethanol", "ethylene", "ammonia", "acetaldehyde", "acetone", "toluene"]
    y = pd.Series(y)
    return X, pd.Series(g), {n: y.eq(i + 1) for i, n in enumerate(names)}


def har():
    z = zipfile.ZipFile(io.BytesIO(archive("har").read("UCI HAR Dataset.zip")))
    root, parts = "UCI HAR Dataset/", {}
    for kind in ("X", "y", "subject"):
        parts[kind] = pd.concat(
            [pd.read_csv(io.BytesIO(z.read(f"{root}{p}/{kind}_{p}.txt")), sep=r"\s+", header=None)
             for p in ("train", "test")], ignore_index=True)
    X = parts["X"].set_axis([f"f{i:03d}" for i in range(parts["X"].shape[1])], axis=1)
    names = ["walking", "upstairs", "downstairs", "sitting", "standing", "laying"]
    y = parts["y"][0]
    return X, parts["subject"][0], {n: y.eq(i + 1) for i, n in enumerate(names)}


def load(name):
    """Returns the table, the feature names and the task names."""
    X, group, tasks = {"mice": mice, "gas": gas, "har": har}[name]()
    frame = pd.concat([X, pd.DataFrame({"group": group}), pd.DataFrame(tasks).astype(int)], axis=1)
    limit = {"gas": 300, "har": 100}.get(name)
    if limit:
        frame = cap(frame, limit)
    return frame, list(X.columns), list(tasks)

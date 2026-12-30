"""Print the development results: what each check measured on clean and on faulty pipelines."""

import json
import sys
from pathlib import Path

import pandas as pd

d = json.loads((Path(__file__).parents[1] / "results" / f"{sys.argv[1]}.json").read_text())["rows"]
t = pd.DataFrame(
    [
        {
            "dataset": r["dataset"],
            "task": r["task"],
            "case": r["case"],
            "model": r["model"],
            "verdict": r["verdict"],
            "findings": "+".join(r["findings"]) or "-",
            "sec": r["seconds"],
            "unseen": r["unseen"]["auc"],
            **{k: v for k, v in r["evidence"].items() if k != "best_columns"},
            "top": r["evidence"]["best_columns"][0][1],
            "gap": max(r["evidence"]["best_columns"][i][1] - r["evidence"]["best_columns"][i + 1][1] for i in range(3)),
        }
        for r in d
    ]
)
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 200)
print(
    t.groupby(["dataset", "case"])
    .agg(
        n=("sec", "size"),
        sec=("sec", "max"),
        flagged=("findings", lambda s: (s != "-").sum()),
        near=("near_copies", "max"),
        near_ref=("near_copies_normal", "max"),
        fam_min=("familiar", "min"),
        fam_max=("familiar", "max"),
        noise=("rerun_noise", "max"),
        label=("label_move", "min"),
        row=("row_move", "min"),
        top=("top", "max"),
        gap=("gap", "max"),
    )
    .round(4)
)
print(t.groupby(["dataset", "case", "findings"]).size().to_string())
print(t[t.case == "plain"].groupby(["dataset", "verdict"]).size())

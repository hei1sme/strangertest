"""Run one part of the study and save every result: python study/run.py dev|final|shift-dev|shift-final"""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"

import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import faults  # noqa: E402
from datasets import FINAL, ORDERED, load  # noqa: E402

from strangertest import Settings, check  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results"
DEV = ["mice", "gas"]
table = lru_cache(1)(load)


def cases(part):
    names = {"dev": DEV, "shift-dev": DEV, "shift-final": list(FINAL), "final": DEV + list(FINAL)}[part]
    for name in names:
        for task in load(name)[2]:
            if part.startswith("shift"):
                todo = [("own_split", m) for m in faults.MODELS]
            else:
                kept = [(f, m) for f in faults.KEPT_FAULTS for m in ("logistic", "forest")]
                tuning = [(f, m) for f in faults.TUNING_FAULTS for m in ("logistic", "forest")]
                clean, new = ([tuple(c.split(":")) for c in x] for x in (faults.TUNING_CLEAN, faults.KEPT_CLEAN))
                todo = tuning + clean if part == "dev" else kept + new + (tuning + clean if name in FINAL else [])
            for case, model in todo:
                yield name, task, case, model


def one(job):
    name, task, case, model = job
    frame, features, _ = table(name)
    data, pipeline = faults.build(frame, features, task, case, model, name in ORDERED)
    start = time.time()
    r = check(pipeline, data, "y", "group", split="split", required=0.9, ordered=name in ORDERED, settings=Settings())
    row = {"dataset": name, "task": task, "case": case, "model": model, "seconds": round(time.time() - start, 1),
           "verdict": r.verdict, "findings": [f.code for f in r.findings], "own": r.own, "unseen": r.unseen,
           "simple": r.simple, "alarms": r.alarms, "evidence": r.evidence}
    scores = r.scores[["group", "label", "score"]] if case == "own_split" else None
    return row, scores


def main(part, workers=8):
    jobs = list(cases(part))
    rows, scores, start = [], {}, time.time()
    with ProcessPoolExecutor(workers) as pool:
        for f in as_completed([pool.submit(one, j) for j in jobs]):
            row, s = f.result()
            rows.append(row)
            if s is not None:
                scores["/".join((row["dataset"], row["task"], row["model"]))] = s
    rows.sort(key=lambda r: (r["dataset"], r["task"], r["case"], r["model"]))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    OUT.mkdir(exist_ok=True)
    text = ",\n".join(json.dumps(r) for r in rows)
    (OUT / f"{part}.json").write_text(f'{{"commit": "{commit}", "minutes": {(time.time() - start) / 60:.1f}, "rows": [\n{text}\n]}}\n')
    if scores:
        import pandas as pd
        pd.concat(scores, names=["run", "i"]).reset_index("run").to_csv(
            OUT / f"{part}-scores.csv.gz", index=False, float_format="%.5g")
    print(f"{part}: {len(rows)} runs in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main(sys.argv[1])

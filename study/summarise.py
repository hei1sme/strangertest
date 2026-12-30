"""Turn saved results into tables, the figure, README.md and docs/REPORT.md. No number is typed by hand."""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from faults import EXPECTED, KEPT_FAULTS, TUNING_FAULTS

from strangertest.metrics import GroupBootstrap, auc

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
NAMES = {"mice": "Mice", "gas": "Gas sensors", "har": "Phone activity"}
GROUP = {"mice": "mouse", "gas": "later period", "har": "person"}
FAULT = {
    "exact_duplicates": "Test rows copied into training", "random_row_split": "Random row split, groups on both sides",
    "label_copy": "Label copied into a column, 2% flipped", "scaler_on_all_rows": "Scaler and imputer fitted on all rows",
    "selection_on_all_labels": "Feature selection with all labels", "near_duplicates": "Test rows copied with 1% noise",
    "late_measurement": "Noisy measurement taken after the outcome", "label_in_sum": "Label hidden in the sum of two columns",
    "renamed_groups": "Same groups under new names", "row_number": "Row number from data sorted by label",
    "target_encoding_all_labels": "Target encoding with test labels", "choice_on_test_labels": "Model chosen on test labels",
    "oversampling_before_split": "Oversampling before the split", "fitted_before": "Model fitted earlier on everything",
}
CLEAN = {"plain": "Plain pipeline, five models", "unseeded_forest": "Forest without a fixed seed",
         "clean_selection": "Feature selection on training rows", "clean_oversampling": "Oversampling of training rows",
         "clean_target_encoding": "Target encoding on training rows"}


def rows(part):
    path = RES / f"{part}.json"
    return json.loads(path.read_text())["rows"] if path.exists() else []


def table(head, body):
    line = "|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|"
    return "\n".join(["| " + " | ".join(head) + " |", line] + ["| " + " | ".join(map(str, b)) + " |" for b in body])


def shift():
    out, dots = {}, []
    for part in ("shift-dev", "shift-final"):
        data = rows(part)
        if not data:
            continue
        scores = pd.read_csv(RES / f"{part}-scores.csv.gz")
        for name in dict.fromkeys(r["dataset"] for r in data):
            mine = [r for r in data if r["dataset"] == name]
            top = [r for r in mine if r["own"]["auc"] >= 0.95]
            fail = [r for r in top if r["unseen"]["auc"] < 0.9]
            total = []
            for r in top:
                s = scores[scores.run == "/".join((name, r["task"], r["model"]))]
                boot = GroupBootstrap(s.group, 1000, seed=0)  # same groups and seed, so draws are paired across models
                y, v = s.label.to_numpy(), s.score.to_numpy()
                total.append(boot._each(lambda w, y=y, v=v: auc(y, v, w)) - r["own"]["auc"])
            low, high = np.nanpercentile(np.mean(total, 0), [2.5, 97.5])
            out[name] = {
                "models": len(mine), "excellent": len(top), "fail": len(fail),
                "clear": sum(r["unseen"]["high"] < 0.9 for r in top),
                "pass_clear": sum(r["unseen"]["low"] >= 0.9 for r in top),
                "own": float(np.mean([r["own"]["auc"] for r in top])),
                "unseen": float(np.mean([r["unseen"]["auc"] for r in top])),
                "change": float(np.mean([r["unseen"]["auc"] - r["own"]["auc"] for r in top])),
                "low": float(low), "high": float(high), "groups": mine[0]["unseen"]["groups"],
                "fa_own": float(np.median([r["alarms"]["own_false_per_1000"] for r in top])),
                "fa_unseen": float(np.median([r["alarms"]["false_per_1000"] for r in top])),
                "worst": min((r["unseen"]["auc"], r["own"]["auc"], r["task"], r["model"]) for r in top),
            }
            dots += [(name, r["model"], r["task"], r["own"]["auc"], r["unseen"]["auc"]) for r in mine]
    return out, dots


def share(data, hit):
    """Count, total, and a 95% interval for the share, resampling tasks."""
    tasks = {}
    for r in data:
        tasks.setdefault((r["dataset"], r["task"]), []).append(hit(r))
    n, k = np.array([len(v) for v in tasks.values()]), np.array([sum(v) for v in tasks.values()])
    pick = np.random.default_rng(0).integers(0, len(n), (4000, len(n)))
    low, high = np.percentile(k[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
    return {"k": int(k.sum()), "n": int(n.sum()), "low": float(low), "high": float(high)}


def is_fault(r):
    return r["case"] in EXPECTED


def caught(r):
    return bool(r["findings"])


def faults_and_alarms():
    parts = {"dev": rows("dev"), "final": rows("final")}
    pick = {
        "dev_faults": [r for r in parts["dev"] if is_fault(r)],
        "dev_clean": [r for r in parts["dev"] if not is_fault(r)],
        "final_faults": [r for r in parts["final"] if is_fault(r)],
        "final_clean": [r for r in parts["final"] if not is_fault(r)],
        "har_faults": [r for r in parts["final"] if is_fault(r) and r["dataset"] == "har"],
        "har_clean": [r for r in parts["final"] if not is_fault(r) and r["dataset"] == "har"],
        "kept_faults": [r for r in parts["final"] if r["case"] in KEPT_FAULTS],
    }
    out = {k: share(v, caught) for k, v in pick.items() if v}
    for k, v in pick.items():
        if v and k.endswith("faults"):
            out[k]["expected"] = sum(bool(set(r["findings"]) & EXPECTED[r["case"]]) for r in v)
            out[k]["accepted"] = sum(r["verdict"] == "accept" for r in v)
            out[k]["silent"] = sum(not r["findings"] and r["verdict"] == "accept" for r in v)
    return out, parts


def cell(data):
    return f"{sum(map(caught, data))}/{len(data)}" if data else "–"


def tables(parts):
    allrows = parts["dev"] + parts["final"]

    def line(case, names):
        mine = [r for r in allrows if r["case"] == case]
        by = [cell([r for r in mine if r["dataset"] == d]) for d in names]
        extra = ""
        if case in EXPECTED:
            extra = [f"{sum(bool(set(r['findings']) & EXPECTED[case]) for r in mine)}/{len(mine)}"]
        return by + (extra or [])

    d = list(NAMES)
    head = ["Planted fault", *NAMES.values(), "Expected finding raised"]
    t = {"tuning_faults": table(head, [[FAULT[c], *line(c, d)] for c in TUNING_FAULTS]),
         "kept_faults": table(head, [[FAULT[c], *line(c, d)] for c in KEPT_FAULTS]),
         "clean": table(["Clean pipeline, with a leakage finding", *NAMES.values()],
                        [[v, *line(c, d)] for c, v in CLEAN.items()])}
    wrong = {}
    for r in allrows:
        if not is_fault(r):
            for f in r["findings"]:
                wrong[f] = wrong.get(f, 0) + 1
    t["false_codes"] = ", ".join(f"`{k}` {v}" for k, v in sorted(wrong.items(), key=lambda x: -x[1])) or "none"
    verdicts = ["accept", "fix first", "reject", "not enough evidence"]
    body = []
    for name in NAMES:
        for label, sel in (("clean", lambda r: not is_fault(r)), ("faulty", is_fault)):
            mine = [r for r in allrows if r["dataset"] == name and sel(r)]
            if mine:
                body.append([f"{NAMES[name]}, {label}", *(sum(r["verdict"] == v for r in mine) for v in verdicts)])
    t["verdicts"] = table(["Pipelines", *verdicts], body)
    return t


def figure(dots):
    names = [n for n in NAMES if any(d[0] == n for d in dots)]
    w, h, top, pad = 300, 330, 46, 30
    lo = min(0.5, min(d[4] for d in dots))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w * len(names) + 40} {h + 60}" '
           'font-family="Manrope,system-ui,sans-serif" font-size="13" font-weight="500"><style>.t{fill:#152344}.g{stroke:#7E93BC}</style>'
           '<rect width="100%" height="100%" rx="14" fill="#EDF1F5"/>']

    def y(v):
        return top + (h - top - pad) * (1 - (v - lo) / (1 - lo))

    for i, n in enumerate(names):
        a, b = 40 + i * w + 45, 40 + i * w + w - 60
        mine = [d for d in dots if d[0] == n and d[3] >= 0.95]
        out.append(f'<text class="t" x="{a - 20}" y="20" font-size="15" font-weight="800">{NAMES[n]}</text>'
                   f'<line class="g" x1="{a - 20}" x2="{b + 20}" y1="{y(.9):.1f}" y2="{y(.9):.1f}" stroke-dasharray="4 4"/>')
        for _, _, _, own, new in mine:
            c = "#FF6B5B" if new < 0.9 else "#214CE8"
            out.append(f'<line x1="{a}" x2="{b}" y1="{y(own):.1f}" y2="{y(new):.1f}" stroke="{c}" stroke-width="1.8" '
                       f'opacity=".65"/><circle cx="{b}" cy="{y(new):.1f}" r="3.5" fill="{c}"/>')
        bad = sum(d[4] < 0.9 for d in mine)
        out.append(f'<text class="t" x="{a}" y="{h + 2}" text-anchor="middle">own test</text>'
                   f'<text class="t" x="{b}" y="{h + 2}" text-anchor="middle">unseen {GROUP[n]}</text>'
                   f'<text class="t" x="{a - 20}" y="{h + 30}">{bad} of {len(mine)} fall below 0.90</text>')
    for v in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
        if v >= lo:
            out.append(f'<text class="t" x="30" y="{y(v) + 4:.1f}" text-anchor="end">{v:.1f}</text>')
    (ROOT / "docs/shift.svg").write_text("".join(out) + "</svg>\n")


def flat(prefix, d):
    for k, v in d.items():
        if isinstance(v, dict):
            yield from flat(f"{prefix}{k}.", v)
        else:
            yield f"{prefix}{k}", v


def main():
    s, dots = shift()
    f, parts = faults_and_alarms()
    total = {k: sum(v[k] for v in s.values()) for k in ("models", "excellent", "fail", "clear", "pass_clear")}
    case = {}
    for r in parts["dev"] + parts["final"]:
        for key in (r["case"], f"{r['case']}.{r['dataset']}", f"{r['case']}.{r['model']}"):
            c = case.setdefault(key, {"k": 0, "n": 0})
            c["k"], c["n"] = c["k"] + caught(r), c["n"] + 1
    plain = [r for r in parts["dev"] if r["case"] == "plain" and r["dataset"] == "gas"]
    unsure = {"k": sum(r["verdict"] == "not enough evidence" for r in plain), "n": len(plain)}
    s = {k: s[k] for k in NAMES if k in s}
    moved = [v for v in s.values() if v["fail"]]
    total |= {"moved_fail": sum(v["fail"] for v in moved), "moved_excellent": sum(v["excellent"] for v in moved)}
    tasks = len({(r["dataset"], r["task"]) for r in parts["final"]})
    f["final_clean"] |= {"tasks": tasks, "task_bound": 1 - 0.05 ** (1 / tasks)}  # exact bound for zero events
    minutes = round(json.loads((RES / "final.json").read_text())["minutes"])
    slower = sum(r["verdict"] == "fix first" and not r["findings"] for r in parts["dev"] + parts["final"] if not is_fault(r))
    summary = {"final_minutes": minutes, "worse_than_simple": slower, "shift": s, "total": total, "faults": f, "gas_unsure": unsure, "case": case}
    (RES / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    t = tables(parts)
    t["shift"] = table(
        ["", *(NAMES[n] for n in s)],
        [["Unseen groups", *(v["groups"] for v in s.values())],
         ["Models fitted", *(v["models"] for v in s.values())],
         ["AUC of at least 0.95 on their own test split", *(v["excellent"] for v in s.values())],
         ["… of these, below 0.90 on unseen groups", *(f"**{v['fail']}**" for v in s.values())],
         ["… of these, clearly below (whole interval)", *(v["clear"] for v in s.values())],
         ["Mean AUC, own split", *(f"{v['own']:.3f}" for v in s.values())],
         ["Mean AUC, unseen groups", *(f"{v['unseen']:.3f}" for v in s.values())],
         ["Mean change (95% interval)", *(f"{v['change']:+.3f} ({v['low']:+.3f} to {v['high']:+.3f})" for v in s.values())],
         ["False alarms per 1,000 items at a 1% base rate, median, own split", *(f"{v['fa_own']:.0f}" for v in s.values())],
         ["… on unseen groups", *(f"{v['fa_unseen']:.0f}" for v in s.values())]])
    if dots:
        figure(dots)
    known = dict(flat("", summary)) | {f"t.{k}": v for k, v in t.items()}

    def fill(m):
        key, _, spec = m[1].partition("|")
        if key not in known:
            raise SystemExit(f"Unknown key {key}")
        return format(known[key], spec) if spec else str(known[key])

    for src, dst in (("docs/readme_text.md", "README.md"), ("docs/report_text.md", "docs/REPORT.md")):
        if (ROOT / src).exists():
            (ROOT / dst).write_text(re.sub(r"\{\{(.+?)\}\}", fill, (ROOT / src).read_text()))
    if "-v" in sys.argv:
        print(json.dumps(summary, indent=1))
        for k, v in t.items():
            print(f"\n{k}\n{v}")


if __name__ == "__main__":
    main()

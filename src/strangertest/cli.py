"""Command line. Exit code: 0 accept, 10 fix first, 20 reject, 30 not enough evidence."""

import argparse
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__, check, report

EXIT = {"accept": 0, "fix first": 10, "reject": 20, "not enough evidence": 30}


def load_pipeline(spec):
    where, _, name = spec.rpartition(":")
    if not where:
        raise ValueError("Give the pipeline as file.py:name or package.module:name.")
    if where.endswith(".py"):
        path = Path(where).resolve()
        if not path.exists():
            raise ValueError(f"{where} does not exist.")
        sys.path.insert(0, str(path.parent))
        found = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(found)
        sys.modules[path.stem] = module
        found.loader.exec_module(module)
    else:
        sys.path.insert(0, "")
        module = importlib.import_module(where)
    if not hasattr(module, name):
        raise ValueError(f"{where} has no {name!r}.")
    return getattr(module, name)


def read(path):
    return pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path)


def save(result, title, html=None, js=None):
    if html:
        Path(html).write_text(report.html(result, title), encoding="utf-8")
        print(f"Report: {html}")
    if js:
        Path(js).write_text(json.dumps(result.to_dict(), indent=1), encoding="utf-8")


def demo(args):
    from .demo import cases, forest

    for name, data in cases().items():
        r = check(forest, data, "trisomic", "mouse", split="split", required=args.required)
        print(f"\nThe same forest, tested on {name}\n{report.text(r)}")
        if args.html:
            save(r, f"Forest tested on {name}", str(Path(args.html) / f"{name.replace(' ', '-')}.html"))
    return 0


def run(args):
    r = check(load_pipeline(args.pipeline), read(args.data), args.target, args.group, split=args.split,
              required=args.required, ordered=args.ordered, threshold=args.threshold, base_rate=args.base_rate,
              max_false_alarms=args.max_false_alarms, trusted=args.trusted)
    print(report.text(r))
    save(r, f"{args.pipeline} on {Path(args.data).name}", args.html, args.json)
    return EXIT[r.verdict]


def main(argv=None):
    p = argparse.ArgumentParser(prog="strangertest", description=__doc__)
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("demo", help="test one model on a bundled dataset, with two splits")
    d.add_argument("--html", metavar="FOLDER", help="existing folder for the two reports")
    d.add_argument("--required", type=float, default=0.9)
    d.set_defaults(go=demo)
    c = sub.add_parser("check", help="test your pipeline on your data")
    c.add_argument("pipeline", help="file.py:name or package.module:name")
    c.add_argument("data", help="CSV or Parquet file with one row per item")
    c.add_argument("--target", required=True, help="column with 0 and 1")
    c.add_argument("--group", required=True, help="column that names the device, customer or period")
    c.add_argument("--split", help="column with 'train' and 'test', the split behind the reported score")
    c.add_argument("--required", type=float, default=0.9, help="AUC needed on unseen groups (default 0.9)")
    c.add_argument("--ordered", action="store_true", help="groups are periods: train only on earlier ones")
    c.add_argument("--threshold", type=float, default=0.5, help="score at which the model raises an alarm")
    c.add_argument("--base-rate", type=float, default=0.01, help="share of positives in real use (default 0.01)")
    c.add_argument("--max-false-alarms", type=float, help="limit per 1,000 items")
    c.add_argument("--trusted", nargs="*", default=[], help="columns confirmed to be known before the outcome")
    c.add_argument("--html", help="write the report here")
    c.add_argument("--json", help="write the numbers here")
    c.set_defaults(go=run)
    args = p.parse_args(argv)
    try:
        return args.go(args)
    except (ValueError, OSError, ImportError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

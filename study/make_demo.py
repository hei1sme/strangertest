"""Write the bundled example from the original archive."""

from pathlib import Path

from datasets import load

frame, features, _ = load("mice")
out = frame.rename(columns={"group": "mouse", "genotype": "trisomic"})[["mouse", *features, "trisomic"]]
path = Path(__file__).resolve().parents[1] / "src/strangertest/mice.csv.gz"
out.to_csv(path, index=False, float_format="%.5g", compression={"method": "gzip", "mtime": 0})

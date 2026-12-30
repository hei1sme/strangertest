import json

import numpy as np
import pytest
from test_strangertest import table

from strangertest import check, report
from strangertest.cli import EXIT, main

MODEL = """
from sklearn.linear_model import LogisticRegression
model = LogisticRegression()
"""


@pytest.fixture
def files(tmp_path):
    (tmp_path / "m.py").write_text(MODEL)
    table().to_csv(tmp_path / "d.csv", index=False)
    return tmp_path


def call(files, *extra):
    base = ["check", f"{files}/m.py:model", f"{files}/d.csv", "--target", "y", "--group", "device", "--split", "split"]
    return main([*base, *extra])


@pytest.mark.parametrize("required, verdict", [("0.85", "accept"), ("0.999", "reject")])
def test_exit_code_and_files(files, required, verdict, capsys):
    code = call(files, "--required", required, "--html", f"{files}/r.html", "--json", f"{files}/r.json")
    assert code == EXIT[verdict]
    assert json.loads((files / "r.json").read_text())["verdict"] == verdict
    page = (files / "r.html").read_text()
    assert verdict.capitalize() in page and "<script" not in page and "http" not in page
    assert verdict.upper() in capsys.readouterr().out


def test_errors_do_not_look_like_a_verdict(files, capsys):
    assert call(files, "--group", "nothing") == 2
    assert main(["check", "missing.py:model", "x.csv", "--target", "y", "--group", "g"]) == 2
    assert 2 not in EXIT.values() and 1 not in EXIT.values()


def test_names_from_the_data_are_escaped():
    d = table().rename(columns={"a": "<img src=x>"})
    d["<b>leak</b>"] = d.y.astype(float)
    r = check(lambda x, a, b: np.random.default_rng(0).random(len(b)), d, "y", "device", split="split")
    page = report.html(r, "<script>alert(1)</script>")
    assert "<script" not in page and "<b>leak" not in page and "<img" not in page

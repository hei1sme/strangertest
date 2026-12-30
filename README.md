![strangertest: 17 of 61 models fell below 0.90 on unseen groups](docs/cover.png)

# strangertest

**The model scores 0.99 on its own test data. What does it score on a device, a person or a month it has never seen?**

strangertest is an acceptance test for binary classifiers. Give it a scikit-learn model or your own pipeline, the data, and
the column that names the group. It *runs the pipeline again* without whole groups, looks for leaks, and answers with one of
four verdicts and the reasons: **accept**, **fix first**, **reject**, or **not enough evidence**.

![The report for a forest that scored 1.000 on its own test split](docs/page.png)

## The main number

> **17 of 61 models that scored at least 0.95 on their own test split fell below 0.90 on groups they had not seen.**
> All of them came from two of the three datasets. On the third, none of 24 did.

![AUC on the own test split and on unseen groups, one line per model](docs/shift.svg)

|  | Mice | Gas sensors | Phone activity |
|---|---:|---:|---:|
| Unseen groups | 72 | 8 | 30 |
| Models fitted | 15 | 30 | 30 |
| AUC of at least 0.95 on their own test split | 13 | 24 | 24 |
| … of these, below 0.90 on unseen groups | **8** | **9** | **0** |
| … of these, clearly below (whole interval) | 5 | 0 | 0 |
| Mean AUC, own split | 0.995 | 0.995 | 0.995 |
| Mean AUC, unseen groups | 0.875 | 0.912 | 0.987 |
| Mean change (95% interval) | -0.121 (-0.154 to -0.090) | -0.083 (-0.128 to -0.041) | -0.008 (-0.014 to -0.004) |
| False alarms per 1,000 items at a 1% base rate, median, own split | 8 | 3 | 6 |
| … on unseen groups | 189 | 24 | 16 |

These are five ordinary models with default settings on 15 tasks from three public datasets, tested on random rows as usual.
The score is ROC AUC. The own score, near 0.995 on average for all three datasets, gave no hint which models would fail.
Only 5 of the 17 are *clearly* below 0.90, with the whole interval under it. How much a model loses depends on the data,
so this is not a rate for models in general.

## Does the test itself work?

We planted 14 kinds of faults into clean pipelines. Five kinds could be used to set the thresholds; nine kinds and one dataset
were kept for a final test that was run once. The rules were [written down first](docs/protocol.md).

| Final test | Flagged |
|---|---:|
| Faults of the nine kept kinds | 205 of 270 |
| All 14 kinds, on the kept dataset | 120 of 168 |
| Clean pipelines (should be 0) | 0 of 126 |

A finding is worth following up, but **silence is weak evidence**: 54 of the 270 pipelines with a kept fault were accepted.

**Planted faults are easier than real ones**, and we wrote both the faults and the checks. Every fault by dataset:
[technical report](docs/REPORT.md).

## Try it

Python 3.11 or later. No GPU, no key, no download beyond the packages.

```bash
git clone https://github.com/hei1sme/strangertest.git && cd strangertest
python -m venv .venv && source .venv/bin/activate
pip install -e .
mkdir out && strangertest demo --html out
```

The demo takes under a minute. It tests one random forest on protein levels from 72 mice, first with random rows and then with other mice.

## Test your own model

```bash
strangertest check my_model.py:forest data.csv --target failed --group device --split split --html report.html
```

The data has one row per item, a 0/1 target, a group column, and optionally a column with `train` and `test`, the split
behind the score you were told. The exit code is for CI: 0 accept, 10 fix first, 20 reject, 30 not enough evidence.

| Option | Meaning |
|---|---|
| `--required 0.9` | AUC the model must reach on unseen groups |
| `--ordered` | groups are periods: train only on earlier ones |
| `--base-rate 0.01 --max-false-alarms 20` | judge false alarms per 1,000 items at a realistic share of positives |
| `--trusted COLUMN …` | you confirmed that these columns are known before the outcome |

Hand over **preprocessing as code**, not as finished columns. A leak inside finished columns cannot be tested:

```python
def pipeline(data, train, test):      # a table and two lists of row positions
    ...                               # your own preprocessing and model
    return scores                     # one per test row
```

```python
from strangertest import check
result = check(pipeline, data, "failed", "device", split="split", required=0.9)
result.verdict, result.reasons
```

See [examples/my_model.py](examples/my_model.py).

## What it checks

1. **Leakage.** Copies of test rows, shared groups, and columns that give the answer away are found in the data. Then the
   pipeline is run again under changes that must not matter: test labels shuffled, half of the test rows removed. If a prediction moves,
   test data was used. With shuffled *training* labels, predictions must change.
2. **Simple baseline.** Is it clearly worse than logistic regression on the same unseen groups?
3. **Unseen groups.** Whole groups are held out. Every group counts equally, and the 95% interval resamples groups, not rows.
4. **False-alarm load.** How many false alarms per 1,000 items at a realistic base rate, and what share of alarms is real?

## What did not work

- **A label hidden in the sum of two columns was never found** (0 of 30). Only single columns are tested.
- **Leaky columns hide among good ones.** A noisy measurement taken after the outcome was flagged in 14 of 30 pipelines. Where an
  honest column predicts almost as well, the leaky one does not stand out. The same happened to a plain copy of the label on the phone data
  (4 of 12).
- **Renamed groups were found on two datasets and never on the third** (0 of 12). There, rows of one person are hardly
  closer to each other than to rows of other people.
- **The first threshold for that check was wrong.** It flagged every clean gas pipeline, so we moved it once, on development data.
- **Few groups give few answers.** With 8 later periods, 16 of 30 plain gas pipelines ended in "not enough evidence".
- Preprocessing fitted on test rows is found only if it changes a prediction. A forest often does not react to a scaler, and then nothing is reported.

## Limits

- **Passing does not prove that a model is safe to deploy.** The unseen groups in your data may differ from the ones you will meet.
- The checks need the pipeline, not only its predictions. A model that arrives already fitted is reported, not tested.
- Binary classification on tables only. AUC decides; the false-alarm load decides only if you set a limit.
- With few groups the usual answer is "not enough evidence". At least 8 are needed, and intervals from 8 groups are rough.
- Running the pipeline executes its code. Use a sandbox if you do not trust the sender.
- strangertest works *before* a model is accepted. To watch an alarm threshold after that, see
  [staleline](https://github.com/hei1sme/staleline).

## Run the study again

```bash
pip install -e ".[study,test]"
for part in shift-dev shift-final dev final; do python study/run.py $part; done
python study/summarise.py
```

It downloads 73 MB from UCI and uses 8 processes; the longest part took about 21 minutes on a busy laptop. No table or number in
this page about the study is typed by hand.

## Credits

Data, all CC BY 4.0: [Mice Protein Expression](https://doi.org/10.24432/C50S3Z) (Higuera, Gardiner and Cios), bundled here in a reduced form;
[Gas Sensor Array Drift](https://doi.org/10.24432/C5RP6W) (Vergara);
[Human Activity Recognition Using Smartphones](https://doi.org/10.24432/C54S4K) (Reyes-Ortiz, Anguita, Ghio, Oneto and Parra).

Existing tools cover other parts: [LeakageDetector](https://arxiv.org/abs/2503.14723) and
[leaklens](https://github.com/Prajwal18py/leaklens) read code for leaks,
[Deepchecks](https://github.com/deepchecks/deepchecks) and [mlleak](https://pypi.org/project/mlleak/) inspect data and splits, and
[Leakly](https://pypi.org/project/Leakly/) runs a permutation test over a whole pipeline.
Group-aware splits come from [scikit-learn](https://scikit-learn.org). We did not find a tool that re-runs a pipeline under these changes
and gives one verdict, which does not mean that none exists.

Built by [Le Nguyen Gia Hung](https://heiisme.me) with Claude Code. MIT licence for the code.

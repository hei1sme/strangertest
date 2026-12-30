# Technical report

Every number on this page is filled in by `study/summarise.py` from the files in [`results/`](../results). The questions,
data split and verdict rules were [written down first](protocol.md).

## 1. How often does an excellent model fail on unseen groups?

Five ordinary models on 15 binary tasks. "Own test split" is a random 75/25 split of rows, the usual default. For unseen
groups the same model is fitted again without whole groups. For the gas sensors, groups are periods and training uses only
earlier periods.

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

![AUC on the own test split and on unseen groups, one line per model](shift.svg)

- The intervals resample whole unseen groups. The score on the own split is taken as reported, without its own uncertainty.
- Models and tasks share the same groups, so the counts are not independent trials, and three datasets do not give a
  rate for models in general.
- For the gas sensors a part of the drop comes from less training data: the first tested period is predicted from two
  earlier ones. There are only 8 test periods, so its intervals are wide.
- A drop is not the fault of the model alone. With a random row split, rows of one group sit on both sides.

## 2. Do the checks catch planted faults?

A cell shows pipelines with at least one leakage finding / pipelines tested. Each fault was planted for logistic regression
and random forest on every task.

**Faults that could be used for tuning.** For the first two datasets these are development results.

| Planted fault | Mice | Gas sensors | Phone activity | Expected finding raised |
|---|---:|---:|---:|---:|
| Test rows copied into training | 6/6 | 12/12 | 12/12 | 30/30 |
| Random row split, groups on both sides | 6/6 | 12/12 | 12/12 | 30/30 |
| Label copied into a column, 2% flipped | 4/6 | 12/12 | 4/12 | 20/30 |
| Scaler and imputer fitted on all rows | 6/6 | 7/12 | 9/12 | 22/30 |
| Feature selection with all labels | 6/6 | 12/12 | 12/12 | 30/30 |

**Faults kept for the final test.** Not used for tuning on any dataset.

| Planted fault | Mice | Gas sensors | Phone activity | Expected finding raised |
|---|---:|---:|---:|---:|
| Test rows copied with 1% noise | 6/6 | 12/12 | 12/12 | 30/30 |
| Noisy measurement taken after the outcome | 4/6 | 6/12 | 4/12 | 14/30 |
| Label hidden in the sum of two columns | 0/6 | 0/12 | 0/12 | 0/30 |
| Same groups under new names | 6/6 | 12/12 | 0/12 | 18/30 |
| Row number from data sorted by label | 4/6 | 12/12 | 8/12 | 24/30 |
| Target encoding with test labels | 6/6 | 12/12 | 12/12 | 30/30 |
| Model chosen on test labels | 6/6 | 12/12 | 11/12 | 29/30 |
| Oversampling before the split | 6/6 | 12/12 | 12/12 | 30/30 |
| Model fitted earlier on everything | 6/6 | 12/12 | 12/12 | 30/30 |

**Clean pipelines.** Any number above zero is a false alarm.

| Clean pipeline, with a leakage finding | Mice | Gas sensors | Phone activity |
|---|---:|---:|---:|
| Plain pipeline, five models | 0/15 | 0/30 | 0/30 |
| Forest without a fixed seed | 0/3 | 0/6 | 0/6 |
| Feature selection on training rows | 0/6 | 0/12 | 0/12 |
| Oversampling of training rows | 0/6 | 0/12 | 0/12 |
| Target encoding on training rows | 0/6 | 0/12 | 0/12 |

| | Flagged | 95% interval, resampling tasks |
|---|---:|---:|
| Kept faults, all three datasets | 205 of 270 | 70% to 82% |
| All faults on the final dataset | 120 of 168 | 64% to 79% |
| Clean pipelines in the final test | 0 of 126 | 0% to 0% |
| … on the final dataset | 0 of 72 | 0% to 0% |

No false alarm in 15 tasks still allows for up to 18% of new tasks having one (exact 95% bound, tasks taken as
independent). The resampling interval above cannot show this, because it has nothing to resample.

False findings by type, development and final together: none.

In the final test, 65 of 330 faulty pipelines were **accepted**.

## 3. Verdicts

| Pipelines | accept | fix first | reject | not enough evidence |
|---|---:|---:|---:|---:|
| Mice, clean | 12 | 0 | 14 | 10 |
| Mice, faulty | 8 | 55 | 18 | 3 |
| Gas sensors, clean | 26 | 0 | 6 | 40 |
| Gas sensors, faulty | 15 | 141 | 4 | 8 |
| Phone activity, clean | 57 | 3 | 5 | 7 |
| Phone activity, faulty | 48 | 119 | 1 | 0 |

A clean pipeline can still be rejected: the requirement was an AUC of 0.90 on unseen groups, and several honest models do
not reach it. That is not a false alarm. The 3 clean pipelines with "fix first" had no leakage finding; they were clearly worse
than logistic regression.

## 4. Why faults were missed

- `revealing_feature` needs a column that stands out: AUC of at least 0.95 alone, and 0.05 more than the next column. On the phone
  data several honest columns reach 0.93 to 0.998 for four of the six tasks, so neither a label copy nor a late measurement stands out.
  The measurement with noise of 0.4 also lies close to the 0.95 limit itself. A lower limit would find more and accuse
  honest columns more often; we did not tune it on these results.
- A label split over two columns is invisible to a test of single columns. 0 of 30 were found, as
  expected in the protocol.
- `familiar_rows` compares the distance from test rows to training rows with the usual distance between groups. For renamed groups the
  ratio was 0.23 (gas) and 0.47 (mice), but 0.94 for the phone data, where a person's rows are no closer than anyone else's.
- `test_labels_used` compares predictions. If the choice made on test labels happens to be the same with other labels, nothing moves.
- `test_rows_used` cannot see a scaler that is fitted on all rows but followed by a forest whose splits do not change. That leak
  does no harm to this score, but it is still there.

## 5. Limits

- The same author wrote the checks and the faults. Kept faults were kept from tuning, not from the author's mind. Several faults
  break exactly the property that a check tests, so their high counts say that the check runs, not that real leaks are as easy.
- The phone features were scaled by their authors over the whole dataset before release, and its windows overlap by half. Both could
  make unseen people look easier than they are. This tool cannot detect either.
- The mice come from one study, the gas sensors are one device over 36 months, and the phone data comes from one phone model.
  None of them shows what happens at another site.
- At most 300 rows per gas batch and 100 per person were used. Models had default settings.
- The false-alarm load assumes that negatives in real use look like negatives here, and that only their share changes.
- Passing all checks does not prove that a model is safe to deploy.

## 6. Reproduce

`python study/run.py dev|final|shift-dev|shift-final`, then `python study/summarise.py`. Each result file names the commit that was checked
out when the run ended. Thresholds were frozen in commit `48a47c1`, before the final test.

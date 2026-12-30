# Technical report

Every number on this page is filled in by `study/summarise.py` from the files in [`results/`](../results). The questions,
data split and verdict rules were [written down first](protocol.md).

## 1. How often does an excellent model fail on unseen groups?

Five ordinary models on 15 binary tasks. "Own test split" is a random 75/25 split of rows, the usual default. For unseen
groups the same model is fitted again without whole groups. For the gas sensors, groups are periods and training uses only
earlier periods.

{{t.shift}}

![AUC on the own test split and on unseen groups, one line per model](shift.svg)

- The intervals resample whole unseen groups. The score on the own split is taken as reported, without its own uncertainty.
- Models and tasks share the same groups, so the counts are not independent trials, and three datasets do not give a
  rate for models in general.
- For the gas sensors a part of the drop comes from less training data: the first tested period is predicted from two
  earlier ones. There are only {{shift.gas.groups}} test periods, so its intervals are wide.
- A drop is not the fault of the model alone. With a random row split, rows of one group sit on both sides.

## 2. Do the checks catch planted faults?

A cell shows pipelines with at least one leakage finding / pipelines tested. Each fault was planted for logistic regression
and random forest on every task.

**Faults that could be used for tuning.** For the first two datasets these are development results.

{{t.tuning_faults}}

**Faults kept for the final test.** Not used for tuning on any dataset.

{{t.kept_faults}}

**Clean pipelines.** Any number above zero is a false alarm.

{{t.clean}}

| | Flagged | 95% interval, resampling tasks |
|---|---:|---:|
| Kept faults, all three datasets | {{faults.kept_faults.k}} of {{faults.kept_faults.n}} | {{faults.kept_faults.low|.0%}} to {{faults.kept_faults.high|.0%}} |
| All faults on the final dataset | {{faults.har_faults.k}} of {{faults.har_faults.n}} | {{faults.har_faults.low|.0%}} to {{faults.har_faults.high|.0%}} |
| Clean pipelines in the final test | {{faults.final_clean.k}} of {{faults.final_clean.n}} | {{faults.final_clean.low|.0%}} to {{faults.final_clean.high|.0%}} |
| … on the final dataset | {{faults.har_clean.k}} of {{faults.har_clean.n}} | {{faults.har_clean.low|.0%}} to {{faults.har_clean.high|.0%}} |

No false alarm in {{faults.final_clean.tasks}} tasks still allows for up to {{faults.final_clean.task_bound|.0%}} of new tasks having one (exact 95% bound, tasks taken as
independent). The resampling interval above cannot show this, because it has nothing to resample.

False findings by type, development and final together: {{t.false_codes}}.

In the final test, {{faults.final_faults.accepted}} of {{faults.final_faults.n}} faulty pipelines were **accepted**.

## 3. Verdicts

{{t.verdicts}}

A clean pipeline can still be rejected: the requirement was an AUC of 0.90 on unseen groups, and several honest models do
not reach it. That is not a false alarm. The {{worse_than_simple}} clean pipelines with "fix first" had no leakage finding; they were clearly worse
than logistic regression.

## 4. Why faults were missed

- `revealing_feature` needs a column that stands out: AUC of at least 0.95 alone, and 0.05 more than the next column. On the phone
  data several honest columns reach 0.93 to 0.998 for four of the six tasks, so neither a label copy nor a late measurement stands out.
  The measurement with noise of 0.4 also lies close to the 0.95 limit itself. A lower limit would find more and accuse
  honest columns more often; we did not tune it on these results.
- A label split over two columns is invisible to a test of single columns. {{case.label_in_sum.k}} of {{case.label_in_sum.n}} were found, as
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

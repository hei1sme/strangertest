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

False findings by type, development and final together: {{t.false_codes}}.

In the final test, {{faults.final_faults.accepted}} of {{faults.final_faults.n}} faulty pipelines were **accepted**.

## 3. Verdicts

{{t.verdicts}}

A clean pipeline can still be rejected: the requirement was an AUC of 0.90 on unseen groups, and several honest models do
not reach it. That is not a false alarm.

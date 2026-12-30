# Protocol

Written on 31 December 2026, before any model was fitted for this project. At that point the three archives had been
downloaded and only their file lists had been looked at. Later changes are listed at the end, with the reason.

## Questions

1. How often does a binary classifier that looks excellent on its own test split fail on groups it has never seen?
2. Can a small set of *executed* checks catch planted leakage faults without raising alarms on clean pipelines?

## What exists, and what is left

| Existing work | What it does |
|---|---|
| LeakageDetector, leaklens (its preprocessing check) | read the code, without running it |
| Deepchecks, mlleak, targetleak, trustcv, Evidently | inspect data, splits, drift and metrics |
| Leakly | runs a permutation test over a whole pipeline |
| eval-toolkit | metrics, intervals and evidence gates for binary classifiers |

Group-aware splits, permutation tests and cluster bootstraps are standard. The angle here is narrower: treat the
pipeline as a black box, *run it again under controlled changes* (test labels hidden, other test rows removed, training
labels shuffled, whole groups held out), join that to one verdict with fixed rules, and measure how often the test
itself is wrong. We did not find a tool that does this. That is not a claim that none exists.

## Data

| Part | Data | Group | Binary tasks | Rows used |
|---|---|---|---|---|
| Development | Mice Protein Expression (UCI 342) | mouse | genotype, behaviour, treatment (3) | all |
| Development | Gas Sensor Array Drift (UCI 224) | batch, in time order | each gas against the rest (6) | at most 300 per batch |
| **Final** | Human Activity Recognition (UCI 240) | person | each activity against the rest (6) | at most 100 per person |

All three are CC BY 4.0 on their UCI pages. Gas batches are ordered, so each batch is tested by a model trained on
earlier batches only, starting with the third.

## The four checks

1. **Leakage**, on the split that was handed over:
   `duplicates` (exact or near copies of test rows in training), `group_overlap` (a group on both sides),
   `familiar_rows` (test rows lie closer to training rows than rows of different groups normally do),
   `revealing_feature` (up to three columns that alone predict the label on unseen groups, far better than the rest),
   `test_labels_used` (predictions change when test labels are shuffled), `test_rows_used` (the prediction for a row
   changes when other test rows are removed), `ignores_training` (predictions do not change when training labels are
   shuffled).
2. **Simple baseline**: logistic regression on the same folds.
3. **Unseen groups**: the pipeline is fitted again without whole groups, with the labels of the held-out rows hidden from it.
   ROC AUC over pooled held-out scores, each group with equal total weight, 95% interval from 1,000 resamples of whole groups.
4. **False-alarm load**: at the model's threshold, false alarms per 1,000 items at the stated base rate, and the share
   of alarms that are real.

## Verdict rules (fixed)

Let `R` be the required AUC on unseen groups. The first rule that applies gives the verdict.

1. `reject`: enough groups, and the upper end of the interval is below `R`.
2. `fix first`: any leakage finding.
3. `not enough evidence`: fewer than 8 groups tested, or fewer than 5 with positives or with negatives, or the
   interval contains `R`.
4. `fix first`: clearly worse than logistic regression (upper end of the paired difference below -0.01), or clearly
   more false alarms than the stated limit (lower end above it).
5. `accept`.

The minimum of 8 groups was chosen because the gas data gives 8 test batches. Intervals from so few groups are rough.
The study uses `R = 0.90` and no limit on false alarms.

## Question 1

Models: logistic regression, k-nearest neighbours, Gaussian naive Bayes, random forest, histogram gradient boosting,
all with usual defaults. Each is fitted on each of the 15 tasks with an ordinary random 75/25 row split.
*Excellent* means AUC of at least 0.95 on that split. *Fails* means AUC below 0.90 on unseen groups; *clearly fails*
means the whole interval is below 0.90. We report counts per dataset and the mean change in AUC, with intervals from
resampling groups. Models on one dataset share groups, so counts are not independent trials.

## Question 2

Every fault is planted into an otherwise clean pipeline (75/25 split by group, preprocessing inside the pipeline), for
logistic regression and random forest.

| Part | Planted faults |
|---|---|
| May be used for tuning, on development data | exact duplicates; random row split; label copied into a column (2% flipped); scaler and imputer fitted on all rows; feature selection on all labels |
| **Kept for the final test** | near duplicates (1% noise); target encoding with test labels; model choice on test labels; oversampling before the split; a noisy measurement taken after the outcome; label hidden in the sum of two columns; the same groups under new names; a model fitted earlier on everything; a row number from label-sorted data |

Clean pipelines: the plain one for all five models, and one with an unseeded random forest (development); feature
selection on training rows only, oversampling of training rows only, target encoding on training rows only (final).

- *Caught*: at least one leakage finding. We also report whether the expected finding was the one raised.
- *False alarm*: any leakage finding on a clean pipeline.
- Final test: kept faults on all three datasets, plus tuning faults and all clean pipelines on the final dataset, plus
  kept clean pipelines on the development datasets. It is run once, after thresholds are frozen in a commit.
- Intervals resample tasks.

What may be tuned on the development part: distance ratio and share for `duplicates`, the ratio for `familiar_rows`, the
AUC and gap for `revealing_feature`, the tolerance for the re-run checks. Nothing else.

## Known weakness of this design

The same author wrote the checks and the faults. Kept faults were kept from tuning, not from the author's mind.
Planted faults are cleaner and easier than real ones. We expect to miss the label split over two columns.

## Changes after this version

1. *After the first development run, before the final test:* the ratio for `familiar_rows` went from 0.8 to 0.6. At 0.8 every
   clean gas pipeline was flagged (ratio 0.798); split groups had ratios of 0.23 to 0.47. No other threshold moved.
2. *While the final test was running, before its results were seen:* if no split is given, the re-run checks now use one of the
   held-out folds. Every pipeline in the study has a split, so no result depends on this.

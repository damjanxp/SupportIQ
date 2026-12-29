# Experiments

Data and split: `docs/data.md`. Full metrics for every run: `reports/runs/`. Unless a
section says otherwise, scores are on the **validation** set (5,000 rows from September
and October 2025).

"New wording" excludes the 693 validation rows in which at least 80% of the 8-word
phrases also occur in training. It shows how much shared templates help a model.

## Rules fixed before the test

1. **Headline metric:** macro F1 over the five labels.
2. **Champion:** the highest validation macro F1 among M1 to M3. Within 0.01 of the best,
   the simplest candidate wins.
3. **Review flag:** sweep thresholds on the top score from 0.40 to 0.90 in steps of 0.05.
   Choose the highest coverage with at least 90% accuracy on accepted rows and at least
   100 accepted rows. If none qualifies, every result needs review.
4. **Test set:** all frozen candidates are evaluated once. Nothing is changed afterwards.
   The code refuses a second run.

## Validation results

| Run | Model | Macro F1 | Accuracy | Top-3 accuracy | Macro F1, new wording |
|---|---|---:|---:|---:|---:|
| `M0-20261229T134056Z` | Majority class | 0.1454 | 0.5712 | 0.8542 | 0.1358 |
| `M1-20261229T134056Z` | TF-IDF + logistic regression, starting settings | 0.7589 | 0.8344 | 0.9884 | 0.7490 |
| `M2-20261229T143453Z` | MiniLM + XGBoost, starting settings | 0.7301 | 0.8122 | 0.9886 | 0.7212 |
| `M3-20261229T143453Z` | M2 + six numeric features, starting settings | 0.7304 | 0.8136 | 0.9874 | 0.7211 |
| `M1-20261229T154209Z` | M1, tuned | **0.7784** | 0.8460 | 0.9882 | 0.7696 |
| `M2-20261229T154322Z` | M2, tuned | 0.7598 | 0.8300 | 0.9884 | 0.7517 |
| `M3-20261229T154322Z` | M3, tuned | 0.7562 | 0.8282 | 0.9890 | 0.7483 |

`M0-20261229T154209Z` repeats M0 for the frozen set, with the same result.

## Tuning

All settings tried are in `reports/tuning.json`.

- **M1** (6 settings): `C` of 1, 3 and 10, with and without balanced class weights. The
  best was `C=10` with balanced weights. It lies at the edge of the grid, so a larger `C`
  might gain a little more. The last step gained 0.003.
- **M2** (8 settings): 200 and 500 rounds, with and without balanced weights, one or four
  encoder windows. The best was 500 rounds, balanced, one window. More rounds might also
  help further.
- **Class weights** gave the largest gain: 0.012 for M1 and 0.02 for M2 with one window.
- **Truncation:** MiniLM reads 256 tokens and cuts 37.0% of training and 42.2% of
  validation texts. Averaging up to four windows did not help: 0.749 against 0.760 for the
  best single-window setting. A simple average may dilute the main topic.
- **Numeric features (M3)** changed macro F1 by +0.0003 with starting settings and by
  -0.0036 after tuning. They add no value and will not be served.

## Speed

Single requests on a laptop CPU (12 logical processors), 20 warm-up and 200 timed
validation texts, from raw text to scores. Encoding is included. Full numbers:
`reports/latency.json`.

| Model | Median | 95th percentile | Peak memory |
|---|---:|---:|---:|
| M1 | 3.3 ms | 4.9 ms | 149 MB |
| M2 | 208 ms | 273 ms | 713 MB |
| M3 | 199 ms | 260 ms | 712 MB |

M2 and M3 took between 23 and 75 seconds to load in two measurements, against about one
second for M1. The laptop was not isolated from other work, so treat these as
approximate.

Training on the same laptop took 15 seconds for the tuned M1 and about 143 seconds for the
tuned M2 and M3. Encoding the training and validation texts once took another 15 minutes.

## Decision

**M1 is the champion.** It has the best validation macro F1, needs no neural encoder and
is about 60 times faster than M2. The review threshold is **0.65**: on validation, 84.3%
of complaints are accepted with 90.1% accuracy and 15.7% go to review.

## Error review

The opening 55 words of 24 validation mistakes of `M1-20261229T134056Z` were read, drawn
at random within the most frequent confusion pairs. Causes are one reader's judgment.

| Likely cause | Cases | Typical pattern (paraphrased) |
|---|---:|---|
| Ambiguous product | 16 | A dispute about a credit report entry, filed under debt collection |
| Mixed complaint | 4 | A debt collector's entry on a credit report |
| Missing information | 3 | Names no product, or the provider name is masked |
| Model error | 1 | A disputed purchase from a bank account, read as a card problem |

- The largest confusion is debt collection predicted as credit reporting (332 of 935).
  The correct label was the second choice in 96% of these cases, so showing the top three
  products helps an agent.
- Apps such as payment services with bank-like accounts blur the line between bank
  accounts and money transfers.
- **Possible fixes:** let agents see both products for mixed complaints, or merge labels
  that consumers do not separate reliably. More model complexity is unlikely to resolve
  labels that contradict the text.

## Final test

Run once on 2026-12-29, after the rules and choices above were committed. 5,000 rows from
November and December 2025. Full report: `reports/final_test.json`.

| Model | Macro F1 | Weighted F1 | Accuracy | Top-3 accuracy | Macro F1, new wording |
|---|---:|---:|---:|---:|---:|
| M0 | 0.1483 | 0.4367 | 0.5890 | 0.8518 | 0.1461 |
| **M1 (champion)** | **0.7655** | 0.8507 | 0.8524 | 0.9902 | 0.7641 |
| M2 | 0.7555 | 0.8387 | 0.8422 | 0.9854 | 0.7546 |
| M3 | 0.7564 | 0.8400 | 0.8436 | 0.9864 | 0.7553 |

"New wording" here excludes 200 test rows that mostly repeat training phrases.

Champion by label:

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Credit reporting or other personal consumer reports | 0.92 | 0.94 | 0.93 | 2,945 |
| Debt collection | 0.78 | 0.72 | 0.75 | 797 |
| Checking or savings account | 0.75 | 0.80 | 0.78 | 517 |
| Money transfer, virtual currency, or money service | 0.68 | 0.58 | 0.63 | 240 |
| Credit card | 0.76 | 0.74 | 0.75 | 501 |

- **Review policy:** at the frozen threshold of 0.65, 85.9% of complaints are accepted
  with 90.5% accuracy and 14.1% go to review. This is close to the validation estimate.
- **Drop from validation:** the champion lost 0.013 macro F1. Money transfer fell the most
  among its labels and is the weakest, with 82 of 240 cases predicted as bank accounts.
- **Size of the lead:** M1 leads M2 and M3 by about 0.01. No significance test was run, so
  this supports "at least as good and much faster", not "clearly more accurate".
- **Money transfer** is the one label where M2 is better: F1 0.67 against 0.63.

The test period is now used. Any later model change needs a new, untouched period.

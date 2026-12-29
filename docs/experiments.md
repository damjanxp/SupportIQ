# Experiments

All scores are on the **validation** set (September and October 2025, 5,000 rows). The
test set is sealed and has not been evaluated. Data: `docs/data.md`. Full metrics are in
`reports/runs/`.

"New wording" excludes the 693 validation rows in which at least 80% of the 8-word
phrases also occur in training. It shows how much shared templates help a model.

| Run | Model | Macro F1 | Accuracy | Top-3 accuracy | Macro F1, new wording |
|---|---|---:|---:|---:|---:|
| `M0-20261229T134056Z` | Majority class | 0.1454 | 0.5712 | 0.8542 | 0.1358 |
| `M1-20261229T134056Z` | TF-IDF + logistic regression | 0.7589 | 0.8344 | 0.9884 | 0.7490 |

## M0: majority class

Always predicts credit reporting. It is a sanity check: 57% accuracy without reading the
complaint, but a macro F1 of only 0.15.

## M1: TF-IDF and logistic regression

Configuration from the brief: word unigrams and bigrams, `min_df=3`, at most 40,000
features, sublinear term frequency, `C=1`. It converged after 6.8 s of fitting on a
laptop CPU. Retraining gave identical metrics.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Credit reporting or other personal consumer reports | 0.85 | 0.97 | 0.90 | 2,856 |
| Debt collection | 0.87 | 0.62 | 0.73 | 935 |
| Checking or savings account | 0.75 | 0.79 | 0.77 | 480 |
| Money transfer, virtual currency, or money service | 0.81 | 0.63 | 0.71 | 281 |
| Credit card | 0.80 | 0.60 | 0.68 | 448 |

- The largest confusion is debt collection predicted as credit reporting: 332 of 935.
  The second largest is credit card predicted as credit reporting: 121 of 448.
- Money transfer is predicted as checking or savings in 79 of 281 cases.
- Shared templates have a small effect: macro F1 drops by 0.01 without them.
- The vocabulary limit of 40,000 was reached, so rarer terms were dropped.

Not tried yet: class weights, other values of `C` and a larger vocabulary. M1 should get
a small validation search before the champion is chosen, so that the comparison with
XGBoost is fair.

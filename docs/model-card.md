# Model card

**Model:** `M1-20261229T154209Z`, TF-IDF with logistic regression (`C=10`, balanced class
weights). Frozen in `reports/frozen.json` with the SHA-256 of its file.

## Intended use

Suggest a product queue for one consumer complaint written in English, so that a person
can route it faster. It is a portfolio project, not a production system.

Do not use it to decide a complaint, to judge the person who wrote it, or to route without
a person who can correct the result.

## Classes

Credit reporting or other personal consumer reports; Debt collection; Checking or savings
account; Money transfer, virtual currency, or money service; Credit card.

These were the five most frequent products in the training period. They cover 88.9% of
eligible complaints in the test period. The model has no "other" class, so a mortgage or
student loan complaint always receives one of the five labels.

## Data

Public CFPB complaint narratives from 2025, with contact details and identifiers masked
and repeated texts removed. The text is the only input. See [data](data.md).

| Partition | Period | Rows |
|---|---|---:|
| Training | January to August | 20,000 |
| Validation | September and October | 5,000 |
| Test | November and December | 5,000 |

## Results on the test set

Macro F1 0.766, weighted F1 0.851, accuracy 85.2%, correct product in the top three 99.0%.

| Label | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| Credit reporting or other personal consumer reports | 0.92 | 0.94 | 0.93 | 2,945 |
| Debt collection | 0.78 | 0.72 | 0.75 | 797 |
| Checking or savings account | 0.75 | 0.80 | 0.78 | 517 |
| Money transfer, virtual currency, or money service | 0.68 | 0.58 | 0.63 | 240 |
| Credit card | 0.76 | 0.74 | 0.75 | 501 |

These figures cover only complaints that belong to the five classes. Complaints about
other products would lower them in real use.

## Review rule

A result is flagged for review when its best score is below 0.65. The threshold was chosen
on validation data. On the test set, 14.1% of complaints were flagged and 90.5% of the
others were correct, so about one unflagged result in ten is wrong.

The threshold was not designed to detect unsupported input. Scores were not calibrated and
should not be read as probabilities.

## Known failures

- **Debt collection or credit reporting:** 182 of 797 debt collection complaints were
  assigned to credit reporting. Many mention both.
- **Money transfer or bank account:** 82 of 240 money transfer complaints were assigned to
  bank accounts, often for payment apps that offer bank-like accounts.
- **Words without context:** the model counts words and short phrases. "This is not about my
  credit card. My checking account was closed without notice." gives Credit card with a
  score of 0.94 and no review flag.
- **Other products:** a synthetic student loan complaint gave Credit reporting with a score
  of 0.76 and no review flag. A mortgage complaint was flagged.
- **Other languages and unrelated text:** always assigned to a class. The three examples
  tried (Spanish, unrelated and random text) were flagged, which is not a guarantee.

## Bias and limits

- The data holds only complaints that people chose to submit and publish. It does not
  represent all consumers.
- The labels are what consumers selected. They can contradict the text.
- Credit reporting is 59% of the test set, and many of its texts follow shared templates.
- The data has no demographic fields used here, so performance across groups of people, and
  for writers with less fluent English, was not measured.
- Topics and wording change. The data ends in December 2025, and later periods were not
  tested.
- The test period has been used. A new model needs a new, untouched period.

## Privacy

Complaint text is processed on the local computer and is not stored or logged by the
service. The model file contains words from real complaints, so it is never published.

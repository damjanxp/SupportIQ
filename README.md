# SupportIQ

SupportIQ will suggest a product queue for an English-language customer complaint,
comparing a TF-IDF baseline with MiniLM embeddings and XGBoost.

**Current state:** Phase 2 complete. The repository contains a time-based dataset built
from public 2025 complaints and two baseline models. On validation, TF-IDF with logistic
regression reaches a macro F1 of 0.76, against 0.15 for always predicting the most common
product. The test set has not been used. See [experiments](docs/experiments.md) and the
[data analysis](reports/eda/README.md).

## Setup (Windows PowerShell)

Requires Python 3.11 or newer. Run from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "setuptools>=70.1" -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
```

The second command needs internet access. It installs the exact dependency versions used
for the recorded results, and a newer setuptools because the one bundled with Python 3.11
cannot build an editable install without the extra `wheel` package.

## Inspect a CSV

```powershell
.\.venv\Scripts\python.exe -m supportiq inspect --input tests/fixtures/complaints.csv
```

`--input` also accepts a ZIP file. This prints a JSON report with counts only, never complaint text. Exit code 0 means
the file was processed, even if some rows were rejected. Exit code 2 means the file
could not be processed, for example because a required column is missing.

Required columns: `Complaint ID`, `Date received`, `Consumer complaint narrative`,
`Product`. Other columns are ignored.

Each rejected row is counted under the first reason that applies:

1. `malformed_row`: the number of values differs from the header
2. `invalid_date`: not MM/DD/YYYY or YYYY-MM-DD
3. `missing_id`
4. `empty_text`
5. `missing_label`
6. `duplicate_id`: an earlier accepted row has the same ID

## Prepare a dataset

Save the CFPB archive files listed in [docs/data.md](docs/data.md) to `data/raw/`, then:

```powershell
.\.venv\Scripts\python.exe -m supportiq prepare --input (Get-ChildItem data/raw/*.zip).FullName --source "CFPB narratives archive, 2025 files" --retrieved-on YYYY-MM-DD
```

This writes the partitions and a manifest to `data/processed/`. The same document
describes redaction, deduplication and the split.

## Analyze, train and predict

```powershell
.\.venv\Scripts\python.exe -m supportiq eda
.\.venv\Scripts\python.exe -m supportiq train-baselines
.\.venv\Scripts\python.exe -m supportiq predict --bundle artifacts/<run id> --text "My card was charged twice."
```

`train-baselines` prints the run IDs. Each run saves a model bundle to the git-ignored
`artifacts/` folder and an aggregate report to `reports/runs/`. Load only bundles created
on your own machine, because the model format can run code. Scores are model outputs, not
guarantees.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use synthetic data and need no internet access.

## Data

`tests/fixtures/complaints.csv` is entirely synthetic. Real complaints
come from a public CFPB archive and stay in the git-ignored `data/` folder.

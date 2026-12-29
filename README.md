# SupportIQ

SupportIQ will suggest a product queue for an English-language customer complaint,
comparing a TF-IDF baseline with MiniLM embeddings and XGBoost.

**Current state:** Phase 1 in progress. The repository contains a data validator and a
pipeline that builds a time-based train, validation and test split. It has been tested
on synthetic data only. No model has been trained and there are no results yet.

## Setup (Windows PowerShell)

Requires Python 3.11 or newer. Run from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "setuptools>=70.1"
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
```

The second command needs internet access once: the setuptools bundled with
Python 3.11 cannot build an editable install without the extra `wheel` package.
The project itself has no dependencies.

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

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Without installing the package (works offline):

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
Remove-Item Env:PYTHONPATH
```

## Data

`tests/fixtures/complaints.csv` is entirely synthetic. Real complaints
come from a public CFPB archive and stay in the git-ignored `data/` folder.

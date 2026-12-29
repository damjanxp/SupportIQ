# SupportIQ

Companies receive complaints as free text, and someone has to decide which team handles
each one. SupportIQ reads an English-language complaint, suggests one of five financial
products and flags uncertain results for a person to review.

It also compares two approaches on the same data: word counts with logistic regression
(TF-IDF), and MiniLM sentence embeddings with XGBoost.

## Results

| Model | Macro F1 | Accuracy | Median time per complaint |
|---|---:|---:|---:|
| Always the most common product | 0.148 | 58.9% | |
| **TF-IDF + logistic regression (in use)** | **0.766** | **85.2%** | **3 ms** |
| MiniLM + XGBoost | 0.756 | 84.2% | 208 ms |
| MiniLM + six text features + XGBoost | 0.756 | 84.4% | 199 ms |

Measured once on 5,000 complaints from November and December 2025. Training used 20,000
complaints from January to August 2025. The simpler model was chosen on validation data
before this test. Its lead is small, but it is about 60 times faster.

**Where it fails:**

- It confuses debt collection with credit reporting, and money transfers with bank
  accounts. Money transfer is the weakest class, with an F1 of 0.63.
- It counts words without understanding them: "This is not about my credit card. My
  checking account was closed" is confidently assigned to Credit card.
- It knows only five products, so a student loan complaint still receives one of them.

More detail: [model card](docs/model-card.md), [experiments](docs/experiments.md),
[data](docs/data.md), [API](docs/api.md), [data analysis](reports/eda/README.md) and
[demo script](docs/walkthrough.md).

## How it works

```mermaid
flowchart LR
  A[CFPB archive] --> B[Validate, redact, remove duplicates]
  B --> C[Split by date]
  C --> D[Train and compare models]
  D --> E[Freeze champion and threshold]
  E --> F[Test once]
  E --> G[Local API]
  G --> H[Web page]
```

## Setup (Windows PowerShell)

Requires Python 3.11 or newer, and Node.js 20.19 or newer for the web page. Run from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "setuptools>=70.1" -r requirements.lock
.\.venv\Scripts\python.exe -m pip install -e . --no-build-isolation
```

Then build the web page:

```powershell
npm --prefix web ci
npm --prefix web run build
```

Installation needs internet access. The second command installs the exact dependency versions used
for the recorded results and a newer setuptools because the one bundled with Python 3.11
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

## Reproduce the experiments

```powershell
.\.venv\Scripts\python.exe -m supportiq eda
.\.venv\Scripts\python.exe -m supportiq train-baselines
.\.venv\Scripts\python.exe -m supportiq download-encoder
.\.venv\Scripts\python.exe -m supportiq train-semantic
.\.venv\Scripts\python.exe -m supportiq tune
.\.venv\Scripts\python.exe -m supportiq train-selected
.\.venv\Scripts\python.exe -m supportiq freeze --runs <M0 run> <M1 run> <M2 run> <M3 run>
.\.venv\Scripts\python.exe -m supportiq final-test
```

`download-encoder` fetches 91 MB from Hugging Face. Encoding all complaints on a laptop CPU
took about 15 minutes, and later runs use a cache. Training prints the run IDs that
`freeze` needs. The repository already contains the recorded reports: `freeze` and
`final-test` refuse to run while `reports/final_test.json` exists.

Each run saves a model to the git-ignored `artifacts/` folder and an aggregate report to
`reports/runs/`. Load only models created on your own machine, because the model format can
run code.

## Run the demo

After training and freezing the models and building the web page:

```powershell
.\.venv\Scripts\python.exe -m supportiq serve
```

Open http://localhost:8000. The service is reachable from this computer only.

## Tests

```powershell
.\.venv\Scripts\ruff.exe check
```

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```powershell
npm --prefix web test
```

The tests use synthetic data and need no internet access. Two tests of known model errors
are skipped if the trained champion is not on this machine.

## Data

`tests/fixtures/complaints.csv` is entirely synthetic. Real complaints
come from a public CFPB archive and stay in the git-ignored `data/` folder.

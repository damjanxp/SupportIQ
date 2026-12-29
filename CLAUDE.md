# SupportIQ

Complaint routing with NLP and XGBoost. The full specification is
`docs/SupportIQ_Claude_Code.pdf` (local only, git-ignored). Page 2 is the execution contract and page 13 lists
the phases. Read `STATUS.md` first, then only the relevant pages of the brief.
If the Read tool cannot open the PDF, use `pdftotext -layout` from Git Bash.

## Working agreement

- Finish one phase at a time, then continue with the next one without waiting, unless a
  decision or approval from the user is needed. (This replaces the brief's stop rule.)
- Test everything before moving on. Never claim a test or result that was not run.
- Explain ML concepts and decisions to the user in Serbian (Latin script). The goal is
  understanding, not just working code. Include one interview question per phase.
- Keep all code, comments and documentation in English.
- At the end of a phase, update `STATUS.md` with results, blockers and the next command.
- Ask before downloading datasets or model weights, uploading data or using paid services.
- The GitHub repository is public. Before each commit, check the staged diff for personal
  details, real complaint text, credentials and local paths. Commit with the GitHub
  noreply address that is set in the local git config.
- Do not push without approval, deploy or change global Python settings.

## Commands (PowerShell, repository root)

    .\.venv\Scripts\python.exe -m supportiq inspect --input tests/fixtures/complaints.csv
    .\.venv\Scripts\python.exe -m unittest discover -s tests -v
    .\.venv\Scripts\python.exe -m supportiq serve
    npm --prefix web test
    npm --prefix web run build

Setup is in `README.md`.

## Structure

- `src/supportiq/data/reader.py`: streaming CSV reader and row validation
- `src/supportiq/data/report.py`: aggregate quality report
- `src/supportiq/data/sanitize.py`: redaction and text fingerprints. Increase
  `SANITIZER_VERSION` when a rule changes
- `src/supportiq/data/split.py`: frozen partitions, label scope and sampling
- `src/supportiq/data/prepare.py`: builds the partitions and the manifest
- `docs/data.md`: data source and evaluation protocol
- `src/supportiq/ml/dataset.py`: loads verified partitions and keeps the test set sealed
- `src/supportiq/ml/train.py`: baseline configurations, training and run reports
- `src/supportiq/ml/metrics.py`, `templates.py`, `bundle.py`, `eda.py`: evaluation,
  near-duplicate detection, saved models and the EDA report
- `src/supportiq/ml/embeddings.py`, `features.py`: MiniLM with its cache, numeric features
- `src/supportiq/ml/selection.py`, `final.py`: tuning, champion, threshold, one-time test
- `src/supportiq/api/`: FastAPI service. It also serves `web/dist` if it was built
- `web/`: React and TypeScript page (Vite, Vitest)
- `src/supportiq/cli.py`: command-line interface
- `docs/experiments.md`: every run with its results. `reports/`: generated output
- `tests/`: unittest suite, with a synthetic fixture in `tests/fixtures/`
- `data/`, `artifacts/`: git-ignored local data and models, created when needed

Add folders and dependencies only in the phase that needs them.

## Rules that protect the results

- The narrative is the only model input. `Product` is the target. Never use other
  complaint columns as features.
- Split by date. Fit everything on training data only, and select on validation.
  Open the test set once, after the configuration is frozen.
- The test set was used on 2026-12-29. Do not change the champion, threshold or labels
  based on it. A new model needs a new, untouched period.
- Never commit or log real complaint text, embeddings or model binaries.
- Commit code before a recorded training run, so its report names a clean revision.
- Default tests must run offline on synthetic data.

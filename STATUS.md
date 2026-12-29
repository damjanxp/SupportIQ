# Status

**Last completed phase:** 2, EDA and baselines (2026-12-29). Awaiting review.

## Phase 2 results

- 55 of 55 tests pass on Windows 11 with Python 3.11.6.
- Validation macro F1: M0 0.1454, M1 0.7589. Details are in `docs/experiments.md`.
- The saved M1 bundle reproduces the scores of the trained model on five synthetic
  requests, and the reported macro F1 when recomputed from the bundle.
- The EDA report is in `reports/eda/README.md`.
- The test set has not been evaluated. The loader refuses to open it without a flag.

## Decisions

- Labels are encoded in the frozen order from the manifest, so all models share columns.
- Reports include a second score without validation rows that reuse training templates.
- Bundles are never overwritten. Loading fails if the model file, sanitizer version or
  scikit-learn version differs.
- The share of complaints truncated by MiniLM is not in the EDA report yet, because it
  needs the MiniLM tokenizer.

## Blockers

None.

## Next step: Phase 3 (brief pages 6 and 7)

Not started. Frozen MiniLM embeddings with a cache, then XGBoost (M2), then M2 plus six
numeric features (M3). Measure the truncation rate.

Ask before downloading: the MiniLM weights from Hugging Face, plus PyTorch,
sentence-transformers and XGBoost for the local environment.

To start, tell Claude Code: `dalje`

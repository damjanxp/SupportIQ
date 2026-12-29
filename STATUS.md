# Status

**Last completed phase:** 1, dataset and split (2026-12-29). Awaiting review.

## Phase 1 results

- 41 of 41 tests pass on Windows 11 with Python 3.11.6.
- `prepare` read 5,442,964 real rows in 3 min 20 s and selected 20,000 / 5,000 / 5,000.
- An independent check found no overlap in IDs or texts between partitions.
- Rebuilding with the input files in reverse order gave byte-identical partitions.
- Counts, labels and limitations are in `docs/data.md`.

## Decisions

- The CFPB removed narratives from its database in August 2026. The official narratives
  archive replaces the filtered export assumed by the brief.
- Fingerprints use the redacted text, and deduplication happens before splitting.
- Sanitizer version 2 fixes masks glued to words and unusual amounts. Both were found in
  the training partition before any model was trained.
- Only exact duplicates are removed, as the brief specifies. Near-duplicate templates are
  documented instead of filtered.
- The original brief is git-ignored because the repository is public.

## Blockers

None.

## Next step: Phase 2 (brief pages 6 to 8)

Not started. Training-only EDA report, majority baseline (M0) and TF-IDF with logistic
regression (M1), saved as the first model bundle. This adds the first dependencies
(scikit-learn and a plotting library).

For evaluation, also report validation scores without rows that closely match training
templates, to show how much those templates help.

To start, tell Claude Code: `dalje`

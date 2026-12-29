# Status

**Completed:** Phase 0, offline inspector (2026-12-29).
**In progress:** Phase 1, dataset and split. The code is finished and tested on synthetic
data. It has not been run on real complaints.

## Phase 1 so far

- 41 of 41 tests pass on Windows 11 with Python 3.11.6.
- `prepare` reads CSV or ZIP files and performs validation, redaction, deduplication, the
  date-based split, sampling and manifest creation.
- Redaction takes about 0.15 ms per 150-word synthetic text.

## Decisions

- The brief assumed a filtered export from the CFPB database, but narratives were
  removed from it in August 2026. The official CFPB narratives archive replaces it. See
  `docs/data.md`.
- Fingerprints use the redacted text. Template complaints that differ only in a phone
  number or account number therefore count as duplicates.
- Deduplication happens before splitting, so a text cannot be in both train and test.
- The original brief is git-ignored because the repository is public.

## Open for Phase 1

1. Get approval to download the six 2025 archive files (434 MB) to `data/raw/`.
2. Run `prepare` and check counts, coverage, labels and warnings.
3. Inspect a small training-only sample for near-duplicate templates and missed
   personal details.
4. Record aggregate results here and in `docs/data.md`.

## Next command, after the download

    .\.venv\Scripts\python.exe -m supportiq prepare --input (Get-ChildItem data/raw/*.zip).FullName --source "CFPB narratives archive, 2025 files" --retrieved-on YYYY-MM-DD

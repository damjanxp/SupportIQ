# Status

**Last completed phase:** 0, offline inspector (2026-12-29). Awaiting review.

## Phase 0 results

- 21 of 21 tests pass on Windows 11 with Python 3.11.6.
- The fixture has 12 rows: 9 accepted, 3 rejected (1 `invalid_date`, 1 `empty_text`,
  1 `duplicate_id`).
- A missing required column returns exit code 2.

## Decisions

- Validation yields a `Complaint` or a `Rejection` per row, so large files can be
  streamed and reports are built separately from reading.
- `malformed_row` was added to the reasons in the brief. An unquoted comma shifts
  values into the wrong columns, which could silently create wrong labels.
- Broken CSV quoting stops the whole file with an error instead of merging rows.
- `setuptools>=70.1` is the build backend. The version bundled with Python 3.11
  cannot create an editable install without the `wheel` package.

## Blockers

None.

## Next step: Phase 1 (brief pages 4 and 5)

Not started. Get a 2025 CFPB export, then build redaction, deduplication, the
date-based split and its manifest. Agree with the user on the download first.

To start, tell Claude Code: `dalje`

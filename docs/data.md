# Data and evaluation protocol

## Source

The CFPB stopped publishing complaint narratives in its Consumer Complaint Database in
August 2026. Current exports have no narrative column. Earlier narratives remain
available in the CFPB's official
[narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/),
split into ZIP files by date received.

The six files covering 2025, with sizes reported by the server on 2026-12-29:

| File on `https://files.consumerfinance.gov/f/documents/` | Bytes |
|---|---:|
| `CCDB_Export_9_January_2025_through_February_2025.zip` | 75,475,199 |
| `CCDB_Export_10_March_2025_through_April_2025.zip` | 68,866,998 |
| `CCDB_Export_11_May_2025_through_June_2025.zip` | 74,546,009 |
| `CCDB_Export_12_July_2025_through_August_2025.zip` | 84,153,614 |
| `CCDB_Export_13_September_2025_through_October_2025.zip` | 67,340,083 |
| `CCDB_Export_14_November_2025_through_December_2025.zip` | 63,867,562 |

They have not been downloaded yet. The manifest will record their checksums.

## Processing order

1. Validate each row (see `README.md`). For repeated IDs, keep the first valid row.
2. Set aside rows received outside 2025.
3. Replace emails, URLs, phone numbers, long identifiers and CFPB masks with
   `[EMAIL]`, `[URL]`, `[PHONE]`, `[ID]` and `[REDACTED]`. Write `{$249.00}` as `$249.00`.
4. Drop texts that contain no letters apart from placeholders.
5. Collapse texts that are equal after redaction, ignoring case, Unicode form and
   whitespace. Keep the earliest date, then the lowest ID.
6. Split by date received, choose labels, then sample.

Redaction does not detect names or postal addresses. It relies on the CFPB's own
scrubbing for those, so processed files stay local and git-ignored.

## Frozen split

| Partition | Dates (inclusive) | Maximum rows |
|---|---|---:|
| train | 2025-01-01 to 2025-08-31 | 20,000 |
| validation | 2025-09-01 to 2025-10-31 | 5,000 |
| test | 2025-11-01 to 2025-12-31 | 5,000 |

- The scope is the five most frequent products in training, with ties broken by name.
  Other products are counted in the manifest but not scored.
- Rows are ordered by the SHA-256 of `42:<complaint ID>` and the first ones are taken,
  so the sample does not depend on file order.
- The command fails if a partition is empty, or if dates, IDs or texts overlap.

## Output

`data/processed/` receives one JSONL file per partition and `manifest.json`, which holds
the source checksums, row counts at each step, label coverage, warnings and a
fingerprint of the dataset. The manifest is written last, so its presence means the run
finished.

# Data and evaluation protocol

## Source

The CFPB stopped publishing complaint narratives in its Consumer Complaint Database in
August 2026. Current exports have no narrative column. Earlier narratives remain
available in the CFPB's official
[narratives archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/),
split into ZIP files by date received.

The six files covering 2025, retrieved on 2026-12-29:

| File on `https://files.consumerfinance.gov/f/documents/` | Bytes |
|---|---:|
| `CCDB_Export_9_January_2025_through_February_2025.zip` | 75,475,199 |
| `CCDB_Export_10_March_2025_through_April_2025.zip` | 68,866,998 |
| `CCDB_Export_11_May_2025_through_June_2025.zip` | 74,546,009 |
| `CCDB_Export_12_July_2025_through_August_2025.zip` | 84,153,614 |
| `CCDB_Export_13_September_2025_through_October_2025.zip` | 67,340,083 |
| `CCDB_Export_14_November_2025_through_December_2025.zip` | 63,867,562 |

`data/processed/manifest.json` records their SHA-256 checksums.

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

## Result (2026-12-29)

Sanitizer version 2, seed 42, dataset fingerprint
`145aff415bb2b9e45df7956711d31509580f600057600740fe29e893e3ade0c6`.
Rebuilding with the input files in reverse order produced identical partitions.

| Step | Rows |
|---|---:|
| Read | 5,442,964 |
| Without a narrative | 4,220,914 |
| No content after redaction | 570 |
| Duplicate text | 644,178 |
| Eligible | 577,302 |

No row was rejected for another reason. 720 of the repeated texts appeared with more
than one label.

| | Train | Validation | Test |
|---|---:|---:|---:|
| Eligible | 428,754 | 76,942 | 71,606 |
| In the five-label scope | 394,022 | 69,147 | 63,661 |
| Coverage | 91.9% | 89.9% | 88.9% |
| Selected | 20,000 | 5,000 | 5,000 |

Selected rows by label:

| Label | Train | Validation | Test |
|---|---:|---:|---:|
| Credit reporting or other personal consumer reports | 12,704 | 2,856 | 2,945 |
| Debt collection | 2,571 | 935 | 797 |
| Checking or savings account | 1,737 | 480 | 517 |
| Money transfer, virtual currency, or money service | 1,624 | 281 | 240 |
| Credit card | 1,364 | 448 | 501 |

## Known limitations

- **Class imbalance.** Credit reporting is 63.5% of training rows and 57.1% of
  validation rows. Accuracy alone would be misleading.
- **Near-duplicate templates remain.** Only exact duplicates are removed. In 693 of 5,000
  validation rows (13.9%), at least 80% of the 8-word phrases also occur in training. Of
  these, 642 are credit reporting complaints. Scores for that label may therefore
  overstate performance on newly written complaints.
- **Redaction is pattern-based.** A scan of the training partition found no remaining
  emails or phone numbers. Names and addresses were not checked systematically.
- About 78% of the complaints had no published narrative, so the data represents only
  people who agreed to publication.

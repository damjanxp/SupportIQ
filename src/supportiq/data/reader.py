"""Streaming CSV reader and row validation for complaint exports."""

import csv
import io
import zipfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from functools import lru_cache
from pathlib import Path
from typing import TextIO

from supportiq.errors import SupportIQError

ID_COLUMN = "Complaint ID"
DATE_COLUMN = "Date received"
TEXT_COLUMN = "Consumer complaint narrative"
LABEL_COLUMN = "Product"
REQUIRED_COLUMNS = (ID_COLUMN, DATE_COLUMN, TEXT_COLUMN, LABEL_COLUMN)

DATE_FORMATS = ("%m/%d/%Y", "%Y-%m-%d")

# Checked in this order. A row is counted under the first reason that applies.
REJECTION_REASONS = (
    "malformed_row",
    "invalid_date",
    "missing_id",
    "empty_text",
    "missing_label",
    "duplicate_id",
)


class InputError(SupportIQError):
    """The file as a whole cannot be processed."""


@dataclass(frozen=True)
class Complaint:
    complaint_id: str
    received_at: date
    # Hidden from repr so that narratives do not leak into logs or tracebacks.
    text: str = field(repr=False)
    label: str


@dataclass(frozen=True)
class Rejection:
    reason: str


# Cached because an export has millions of rows but few distinct dates.
@lru_cache(maxsize=10_000)
def parse_date(value: str) -> date | None:
    """Parse MM/DD/YYYY or YYYY-MM-DD. Return None for anything else."""
    for date_format in DATE_FORMATS:
        try:
            return datetime.strptime(value.strip(), date_format).date()
        except ValueError:
            continue
    return None


def read_complaints(
    path: Path, member: str | None = None, accepted_ids: set[str] | None = None
) -> Iterator[Complaint | Rejection]:
    """Yield one result per data row of a CSV or ZIP file, in file order.

    Only the accepted IDs are held in memory, so large exports can be streamed.
    A ZIP with several CSV files needs an explicit member name. Pass the same
    accepted_ids set for several files to detect duplicate IDs across them.
    Raises InputError if the file is unreadable or lacks a required column.
    """
    if accepted_ids is None:
        accepted_ids = set()
    try:
        with _open_text(path, member) as handle:
            # strict=True reports broken quoting instead of silently merging rows.
            rows = csv.reader(handle, strict=True)
            try:
                yield from _validate_rows(rows, accepted_ids)
            except csv.Error as error:
                raise InputError(
                    f"invalid CSV near line {rows.line_num}: {error}"
                ) from error
    except UnicodeDecodeError as error:
        raise InputError(f"{path} is not valid UTF-8") from error
    except (zipfile.BadZipFile, zlib.error, EOFError) as error:
        raise InputError(f"{path} is a damaged ZIP file: {error}") from error
    except OSError as error:
        raise InputError(f"cannot read {path}: {error.strerror or error}") from error


@contextmanager
def _open_text(path: Path, member: str | None) -> Iterator[TextIO]:
    # utf-8-sig accepts files with or without a byte-order mark.
    # newline="" lets the csv module handle newlines inside quoted fields.
    if path.suffix.lower() != ".zip":
        if member is not None:
            raise InputError("a member name is only valid for ZIP files")
        with path.open(encoding="utf-8-sig", newline="") as handle:
            yield handle
        return
    with zipfile.ZipFile(path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        if member is None and len(names) != 1:
            raise InputError(
                f"expected one CSV in the ZIP, found {len(names)}; choose one with --member"
            )
        if member is not None and member not in names:
            raise InputError(f"the ZIP has no CSV named {member}")
        # Streamed from the archive, so nothing is extracted to disk.
        with (
            archive.open(member or names[0]) as binary,
            io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as handle,
        ):
            yield handle


def _validate_rows(
    rows: Iterator[list[str]], accepted_ids: set[str]
) -> Iterator[Complaint | Rejection]:
    header = [name.strip() for name in next(rows, [])]
    missing = [name for name in REQUIRED_COLUMNS if name not in header]
    if missing:
        raise InputError("missing required columns: " + ", ".join(missing))
    repeated = [name for name in REQUIRED_COLUMNS if header.count(name) > 1]
    if repeated:
        raise InputError("repeated required columns: " + ", ".join(repeated))

    positions = [header.index(name) for name in REQUIRED_COLUMNS]
    for row in rows:
        if not row:  # A completely blank line is not a record.
            continue
        if len(row) != len(header):
            # Values may have shifted, so no column can be trusted.
            yield Rejection("malformed_row")
            continue
        result = _validate_row(*(row[i].strip() for i in positions))
        if isinstance(result, Complaint):
            if result.complaint_id in accepted_ids:
                result = Rejection("duplicate_id")
            else:
                accepted_ids.add(result.complaint_id)
        yield result


def _validate_row(
    complaint_id: str, received: str, text: str, label: str
) -> Complaint | Rejection:
    received_at = parse_date(received)
    if received_at is None:
        return Rejection("invalid_date")
    if not complaint_id:
        return Rejection("missing_id")
    if not text:
        return Rejection("empty_text")
    if not label:
        return Rejection("missing_label")
    return Complaint(complaint_id, received_at, text, label)

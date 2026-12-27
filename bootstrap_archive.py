"""Paired percentile bootstrap for the experimental units in the results archive."""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
import zipfile
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import numpy as np


CORE = "01_unit_core.csv"
DIRECTED = "07a_directed_wiki_vote.csv"
SOURCE_ERROR = "05_source_error_ws.csv"
SOURCE_SHEETS = {
    CORE: "01_UNIT_CORE",
    DIRECTED: "07_DIRECTED_WIKI",
    SOURCE_ERROR: "05_SOURCE_ERR_WS",
}
COMPARISONS = {
    "core": (CORE, (("FD - RBSCB", "red_FD_full", "red_RBSCB"),)),
    "matched": (CORE, (("FD - matched Brandes", "red_FD_full", "red_matched_Brandes"),)),
    "ablation": (CORE, (
        ("Static bypass increment", "red_static_plus_bypass", "red_static_no_bypass"),
        ("Residual bypass increment", "red_FD_full", "red_FD_lambda0"),
    )),
    "directed": (DIRECTED, (("FD - RBSCB", "red_FD", "red_RBSCB"),)),
    "source-error": (SOURCE_ERROR, (("FD - RBSCB", "red_FD", "red_RBSCB"),)),
}
OUTPUT_COLUMNS = (
    "analysis", "contrast", "network", "setting", "unit", "n_pairs",
    "mean_pp", "ci_lower_pp", "ci_upper_pp", "confidence", "resamples", "seed",
    "source_csv", "source_sheet", "source_rows",
)


def paired_interval(differences, resamples=100_000, confidence=0.95, seed=20260326):
    """Return mean and percentile bounds by resampling whole paired differences."""
    values = np.asarray(differences, dtype=float)
    if values.ndim != 1 or values.size < 2 or not np.isfinite(values).all():
        raise ValueError("Each comparison requires at least two finite paired differences")
    if resamples < 1 or not 0 < confidence < 1 or seed < 0:
        raise ValueError("Use positive resamples, confidence between zero and one, and a nonnegative seed")

    rng = np.random.default_rng(seed)
    bootstrap_means = np.empty(resamples)
    batch_size = max(1, 2_000_000 // values.size)
    for start in range(0, resamples, batch_size):
        stop = min(start + batch_size, resamples)
        indices = rng.integers(0, values.size, size=(stop - start, values.size))
        bootstrap_means[start:stop] = values[indices].mean(axis=1)
    tail = (1 - confidence) / 2
    lower, upper = np.quantile(bootstrap_means, [tail, 1 - tail])
    return float(values.mean()), float(lower), float(upper)


@contextmanager
def open_csv(archive_path, member):
    if archive_path.is_dir():
        with (archive_path / member).open(encoding="utf-8-sig", newline="") as source:
            yield source
    else:
        with zipfile.ZipFile(archive_path) as archive:
            if archive.namelist().count(member) != 1:
                raise ValueError(f"ZIP must contain exactly one root entry named {member}")
            with archive.open(member) as source, io.TextIOWrapper(source, encoding="utf-8-sig", newline="") as stream:
                yield stream


def read_rows(archive_path, member, left, right):
    required = {"source_sheet", "source_row", "network", left, right}
    if member == DIRECTED:
        required.update(("orientation", "source_set_id"))
    else:
        required.update(("unit", "unit_id"))
    if member == SOURCE_ERROR:
        required.update(("fraction_replaced", "true_sources_protected"))

    with open_csv(archive_path, member) as source:
        reader = csv.DictReader(source, strict=True)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not all(headers):
            raise ValueError(f"{member}: blank or duplicated column names")
        missing = required.difference(headers)
        if missing:
            raise ValueError(f"{member}: missing columns {', '.join(sorted(missing))}")
        for row in reader:
            if None in row or any(row[column] is None for column in headers):
                raise ValueError(f"{member} CSV line {reader.line_num}: invalid number of fields")
            missing = [column for column in sorted(required) if not row[column].strip()]
            if missing:
                raise ValueError(f"{member} CSV line {reader.line_num}: empty fields {', '.join(missing)}")
            yield reader.line_num, row


def group_context(member, row):
    """Return network, setting, resampling unit and local observation ID."""
    network = row["network"].strip()
    if member == DIRECTED:
        return network, row["orientation"].strip(), "source_set", int(row["source_set_id"])

    unit, unit_id = row["unit"].strip(), int(row["unit_id"])
    if member == SOURCE_ERROR:
        fraction = float(row["fraction_replaced"])
        protected = row["true_sources_protected"].strip() == "yes"
        if network != "WS" or unit != "graph" or not protected or not 0 <= fraction <= 1:
            raise ValueError("Source-error analysis expects protected WS graph pairs and a replacement fraction in [0, 1]")
        return network, f"fraction_replaced={fraction:g}", unit, unit_id
    if unit not in {"graph", "source_set", "source_set_assumed_20"}:
        raise ValueError(f"Unexpected resampling unit {unit!r}")
    return network, "", unit, unit_id


def paired_groups(archive_path, member, left, right):
    groups = defaultdict(dict)
    source_locations = set()
    for line, row in read_rows(archive_path, member, left, right):
        try:
            network, setting, unit, unit_id = group_context(member, row)
            source_sheet, source_row = row["source_sheet"].strip(), int(row["source_row"])
            if source_sheet != SOURCE_SHEETS[member]:
                raise ValueError(f"Expected source worksheet {SOURCE_SHEETS[member]}")
            if source_row < 2 or unit_id < 1:
                raise ValueError("Expected positive unit ID and Excel data row number")
            location = source_sheet, source_row
            if location in source_locations:
                raise ValueError(f"Duplicate Excel location {location!r}")
            source_locations.add(location)
            if unit == "source_set_assumed_20":
                continue

            difference = float(row[left]) - float(row[right])
            if not math.isfinite(difference):
                raise ValueError(f"Expected finite {left} and {right} values")
            group = groups[(network, setting, unit, source_sheet)]
            if unit_id in group:
                raise ValueError(f"Duplicate {unit} ID {unit_id} for {network} {setting}".strip())
            group[unit_id] = difference, source_row
        except ValueError as exc:
            raise ValueError(f"{member} CSV line {line}: {exc}") from exc
    if not groups:
        raise ValueError(f"{member}: no eligible paired observations")
    settings = {(network, setting) for network, setting, _, _ in groups}
    if len(settings) != len(groups):
        raise ValueError(f"{member}: mixed resampling units within a network and setting")
    return groups


def row_reference(rows):
    ordered = sorted(rows)
    if ordered == list(range(ordered[0], ordered[-1] + 1)) and len(ordered) > 1:
        return f"{ordered[0]}-{ordered[-1]}"
    return ",".join(map(str, ordered))


def analyze(archive_path, analysis="core", resamples=100_000, confidence=0.95, seed=20260326):
    """Return output rows with the source unit and worksheet rows behind each interval."""
    output = []
    selected = COMPARISONS if analysis == "all" else (analysis,)
    for name in selected:
        member, contrasts = COMPARISONS[name]
        for label, left, right in contrasts:
            for (network, setting, unit, sheet), group in paired_groups(archive_path, member, left, right).items():
                differences, rows = zip(*(group[unit_id] for unit_id in sorted(group)))
                try:
                    mean, lower, upper = paired_interval(differences, resamples, confidence, seed)
                except ValueError as exc:
                    raise ValueError(f"{member}, {network} {setting}: {exc}") from exc
                output.append((
                    name, label, network, setting, unit, len(differences),
                    f"{mean:.6f}", f"{lower:.6f}", f"{upper:.6f}", confidence, resamples, seed,
                    member, sheet, row_reference(rows),
                ))
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Write paired percentile intervals from the archived aggregate CSVs to standard output.",
        epilog="Graph and source-set groups are resampled at their recorded level. Assumed source sets are excluded.",
    )
    parser.add_argument("archive", type=Path, help="results ZIP or directory of extracted CSVs")
    parser.add_argument("--analysis", choices=(*COMPARISONS, "all"), default="core", help="comparison family (default: core)")
    parser.add_argument("--resamples", type=int, default=100_000, help="bootstrap samples per contrast (default: 100000)")
    parser.add_argument("--confidence", type=float, default=0.95, help="pointwise confidence level (default: 0.95)")
    parser.add_argument("--seed", type=int, default=20260326, help="bootstrap seed (default: 20260326)")
    args = parser.parse_args(argv)
    if args.resamples < 1 or not 0 < args.confidence < 1 or args.seed < 0:
        parser.error("use positive resamples, confidence between zero and one, and a nonnegative seed")
    try:
        output = analyze(args.archive, args.analysis, args.resamples, args.confidence, args.seed)
    except (OSError, ValueError, csv.Error, zipfile.BadZipFile) as exc:
        parser.exit(1, f"Error: {exc}\n")
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(OUTPUT_COLUMNS)
    writer.writerows(output)


if __name__ == "__main__":
    main()

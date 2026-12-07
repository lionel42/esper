"""``esper update``: bring a data directory up to date with the h5 files of its runs."""

from __future__ import annotations

import argparse
import sys

from esper.cli.common import (
    Command,
    add_data_dir,
    add_workers,
    print_processing_failures,
)

HELP = "Bring a data directory up to date with the h5 files of its runs (check, calibrate, chromatograms, upload, process)"
DESCRIPTION = (
    "For the h5 files of the update: section of the esper.yaml of the data directory (h5_dirs, "
    "since), do the steps that are missing or outdated: check (twutils check: the bad runs stop "
    "there), calibrate, then chromatograms and upload, and gcwerks (with a gcwerks_chromatograms: "
    "section); then esper process. A step is done again when its inputs changed (options, version "
    "of its code, rt of a filament failure), a step it depends on was done again, or its output is "
    "missing. The steps that failed and the bad runs are not tried again unless their h5 file or "
    "the inputs of that step changed (--retry). Run it as often as the runs come (see esper.update)."
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    from esper.update import STEPS

    add_data_dir(parser)
    parser.add_argument(
        "--force",
        nargs="+",
        choices=STEPS,
        default=(),
        metavar="STEP",
        help=f"do these steps again on all the runs, and the steps that depend on them ({', '.join(STEPS)})",
    )
    parser.add_argument(
        "--retry",
        action="store_true",
        help="try again the steps that failed and the bad runs (from the check)",
    )
    parser.add_argument("--runs", nargs="+", metavar="NAME", help="only these runs")
    parser.add_argument(
        "--no-process",
        action="store_true",
        help="do not run esper process after the runs",
    )
    add_workers(parser)


def run(args: argparse.Namespace) -> int:
    from esper.db import SchemaVersionError
    from esper.update import UpdateConfigError, UpdateError, update

    try:
        summary = update(
            args.data_dir,
            force=args.force,
            retry=args.retry,
            runs=args.runs,
            process=not args.no_process,
            workers=args.workers,
            report=print,
        )
    except (UpdateConfigError, UpdateError, SchemaVersionError) as e:
        print(e, file=sys.stderr)
        return 2
    parts = [
        f"{len(summary.done)} updated",
        f"{len(summary.up_to_date)} up to date",
        f"{len(summary.bad)} bad",
        f"{len(summary.flagged)} flagged",
        f"{len(summary.failed)} failed",
    ]
    if summary.left_bad or summary.left_failed:
        parts.append(
            f"left out: {len(summary.left_bad)} bad, {len(summary.left_failed)} failed before (--retry)"
        )
    if summary.too_recent:
        parts.append(f"{len(summary.too_recent)} too recent")
    print("Runs: " + ", ".join(parts))
    for name, step, error in summary.failed:
        print(f"  FAILED {name} at {step}: {error}", file=sys.stderr)
    for name, qc in summary.bad:
        print(f"  BAD {name}: {qc}", file=sys.stderr)
    for name, qc in summary.flagged:
        print(f"  FLAGGED {name}: {qc}", file=sys.stderr)
    if (
        summary.process is not None
    ):  # all of them; the new ones are reported (Mattermost)
        print_processing_failures(summary.process)
    return 1 if summary.any_failed else 0


COMMAND = Command(
    name="update",
    help=HELP,
    add_arguments=add_arguments,
    run=run,
    description=DESCRIPTION,
)

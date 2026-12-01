"""``esper gcwerks-chromatograms``: the chromatograms of h5 files for GCwerks."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from esper.cli.common import (
    Command,
    add_block,
    add_files,
    add_ionisation,
    add_segments,
    files,
)

logger = logging.getLogger(__name__)

HELP = (
    "Chromatograms of h5 files for GCwerks (the m/z windows of its peak identification)"
)
DESCRIPTION = (
    "Sum the spectra of h5 files in the m/z windows of the ions of the GCwerks peak "
    "identification (the version that applies at the start of each run), in their rt "
    "windows, with the mass calibration at each scan and no baseline removed, and write "
    "them as GCwerks reads them: <output dir>/<run> (see esper.gcwerks_chromatograms). "
    "The peakid and the output directory are the gcwerks_chromatograms: of the esper.yaml "
    "of --data-dir, or the options. The runs whose file exists are skipped (--force: "
    "written again)."
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    add_files(parser)
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="esper data directory: the gcwerks_chromatograms: of its esper.yaml "
        "(peakid, output_dir, ...)",
    )
    parser.add_argument(
        "--peakid",
        type=Path,
        help="GCwerks peakid directory (integrator/<channel>/peakid: the version that "
        "applies at the start of each run), or one peakid file for all the runs",
    )
    parser.add_argument("--output-dir", type=Path, help="output directory")
    parser.add_argument(
        "-f", "--force", action="store_true", help="write the files that exist again"
    )
    parser.add_argument(
        "--mass-cal",
        type=Path,
        help="mass calibration file (*_mc.json, or legacy *_mc.txt); default: searched "
        "next to the h5 file",
    )
    add_segments(
        parser,
        "segments read (summed): 1, or 1:3 for 1 and 2. Required for files with "
        "several segments (EI/CI instruments); selects the calibration file",
    )
    add_ionisation(parser)
    add_block(parser)


def run(args: argparse.Namespace) -> int:
    from esper.gcwerks_chromatograms import (
        CONFIG_KEY,
        GCWerksChromatogramsConfig,
        gcwerks_chromatograms_to_file,
        read_config,
    )

    paths = files(args.files)
    if not paths:
        return 1
    try:
        config = (
            read_config(args.data_dir)
            if args.data_dir
            else GCWerksChromatogramsConfig()
        )
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    peakid = args.peakid or config.peakid
    output_dir = args.output_dir or config.output_dir
    missing = [
        option
        for option, value in (("--peakid", peakid), ("--output-dir", output_dir))
        if value is None
    ]
    if missing:
        print(
            f"Give {' and '.join(missing)}, or --data-dir with them in the {CONFIG_KEY}: "
            "of its esper.yaml",
            file=sys.stderr,
        )
        return 2
    failed = 0
    for path in paths:
        try:
            written = gcwerks_chromatograms_to_file(
                path,
                config,
                output_dir=output_dir,
                force=args.force,
                peakid=peakid,
                segments=args.segments,
                calibration=args.mass_cal,
                ionisation=args.ionisation,
                block=args.block,
            )
        except Exception as e:
            logger.exception(f"{path}: GCwerks chromatograms failed")
            print(f"  GCWERKS CHROMATOGRAMS FAILED {path}: {e!r}", file=sys.stderr)
            failed += 1
            continue
        print(written if written else f"{path}: exists, skipped")
    return 1 if failed else 0


COMMAND = Command(
    name="gcwerks-chromatograms",
    help=HELP,
    add_arguments=add_arguments,
    run=run,
    description=DESCRIPTION,
)

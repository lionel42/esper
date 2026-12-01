"""Step 0: choose the run to analyse.

usage: python pick_run.py [--date yymmdd|today] [--type air]

Prints the name of the newest run of that type in the esper data directory that esper has
processed (its identification is done) and that is not yet listed in runs.csv (findings log).
With --date, only runs of that day are considered. Runs esper update has not finished yet are
not in the database, or not identified, and are skipped. Exits with status 1 if there is none.
"""

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--date", default=None)
ap.add_argument("--type", default="air")
args = ap.parse_args()

state = Path(
    os.environ.get(
        "ALPINAC_UNKNOWNS_DIR", Path.home() / ".local/share/alpinac/unknowns"
    )
)
runs_csv = state / "runs.csv"
done = set()
if runs_csv.exists():
    done = {
        line.split(",", 1)[0] for line in runs_csv.read_text().splitlines()[1:] if line
    }

day = dt.date.today().strftime("%y%m%d") if args.date == "today" else args.date
r = C.runs()
r = r[
    (r.sample_type == args.type)
    & r.identified.astype(bool)
    & r.chromatogram_file.notna()
]
r = r[~r.name.isin(done)]
if day:
    r = r[r.name.str.startswith(day)]
if r.empty:
    sys.exit(
        f"no un-analysed {args.type} run processed by esper in {C.DATA_DIR}"
        + (f" for {day}" if day else "")
    )
print(r.name.iloc[-1])

"""Sandboxes of the esper data directory: reprocess a few runs with some esper code, and
compare two sandboxes, without ever writing to the real data directory.

A sandbox is a small esper data directory: a copy of the database (all runs, SQLite backup
of the real one, opened read-only), the chromatograms of the runs asked for (copied), and
an esper.yaml with the same ``instrument`` and ``processing`` as the real one.

    sandbox.py run OUT RUN [RUN ...] --src CLONE [--steps peaks fit]
        make OUT (if missing) and process RUN(s) there again (--force) with the esper of
        CLONE/src (a git checkout), not the installed one
    sandbox.py compare BEFORE AFTER RUN [RUN ...] [--all]
        what changed in the compounds of RUN(s) between two sandboxes
    sandbox.py test FILE [FILE ...] --src BASE [-k EXPR]
        run test files (e.g. the new test of a fix) against the esper of BASE: it must fail
        there if it shows the bug
    sandbox.py make OUT RUN [RUN ...]       only the copy
    sandbox.py process OUT RUN [RUN ...] --src CLONE

Read a sandbox with the esper-nontarget scripts: ``import common as C;
C.use_data_dir("OUT")`` (or ``ESPER_DATA_DIR=OUT`` for a whole script).
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import yaml

DATA_DIR = Path(os.environ.get("ESPER_DATA_DIR", "/media/Shuttle/TOF-Data/esper"))
RUN_RE = re.compile(r"^(\d{6})\.(\d{4})\.[A-Za-z0-9-]+\.\d+$")
DROPPED_KEYS = ("database", "update", "gcwerks_chromatograms")


def real_database(data_dir: Path) -> Path:
    config = yaml.safe_load((data_dir / "esper.yaml").read_text()) or {}
    database = config.get("database")
    return (
        data_dir / Path(database).expanduser()
        if database
        else data_dir / "esper.sqlite"
    )


def check_out(out: Path) -> None:
    real = {DATA_DIR.resolve(), real_database(DATA_DIR).resolve().parent}
    if out.resolve() in real or DATA_DIR.resolve() in out.resolve().parents:
        sys.exit(f"{out}: inside the real data directory, refused")


def check_run(run: str) -> re.Match:
    m = RUN_RE.match(run)
    if not m:
        sys.exit(f"{run}: not a run name (yymmdd.hhmm.type.n)")
    return m


def make(out: Path, runs: list[str]) -> None:
    check_out(out)
    for run in runs:
        check_run(run)
    out.mkdir(parents=True, exist_ok=True)
    db_out = out / "esper.sqlite"
    if not db_out.exists():
        config = yaml.safe_load((DATA_DIR / "esper.yaml").read_text()) or {}
        for key in DROPPED_KEYS:
            config.pop(key, None)
        config["database"] = "esper.sqlite"
        (out / "esper.yaml").write_text(
            "# sandbox of "
            + str(DATA_DIR)
            + " (skill esper-fix): never the real data\n"
            + yaml.safe_dump(config, sort_keys=False)
        )
        src = sqlite3.connect(f"file:{real_database(DATA_DIR)}?mode=ro", uri=True)
        tmp = db_out.with_suffix(".part")
        dst = sqlite3.connect(tmp)
        src.backup(dst)
        dst.close()
        src.close()
        tmp.rename(db_out)
        print(f"{out}: database copied")
    chrom_out = out / "chromatograms"
    chrom_out.mkdir(exist_ok=True)
    for run in runs:
        files = sorted((DATA_DIR / "chromatograms").glob(f"{run}.*"))
        if not files:
            sys.exit(f"{run}: no chromatograms in {DATA_DIR / 'chromatograms'}")
        for f in files:
            if not (chrom_out / f.name).exists():
                shutil.copy2(f, chrom_out / f.name)
        print(f"{run}: {len(files)} chromatogram file(s) copied")


def esper_env(src: Path) -> dict:
    """The environment that makes python import the esper of the checkout ``src``."""
    code = src / "src"
    if not (code / "esper" / "__init__.py").exists():
        sys.exit(f"{src}: no src/esper in it")
    env = dict(os.environ, PYTHONPATH=str(code))
    env.pop("ESPER_DATA_DIR", None)
    used = subprocess.run(
        [sys.executable, "-c", "import esper; print(esper.__file__)"],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if not Path(used).resolve().is_relative_to(code.resolve()):
        sys.exit(f"esper imported from {used}, not from {code}")
    head = subprocess.run(
        ["git", "-C", str(src), "log", "-1", "--format=%h %s"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    print(f"esper code: {code} ({head})", flush=True)
    return env


def test(src: Path, files: list[Path], k: str | None) -> int:
    """Run test files (e.g. the new test of a fix branch) against the esper of ``src``."""
    cmd = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        *map(str, files),
    ]
    if k:
        cmd += ["-k", k]
    return subprocess.run(cmd, env=esper_env(src)).returncode


def process(out: Path, runs: list[str], src: Path, steps: list[str] | None) -> int:
    check_out(out)
    if not (out / "esper.sqlite").exists():
        sys.exit(f"{out}: not a sandbox (make it first)")
    env = esper_env(src)
    status = 0
    for run in runs:
        m = check_run(run)
        start = datetime.strptime(m[1] + m[2], "%y%m%d%H%M")
        cmd = [
            sys.executable,
            "-m",
            "esper.cli.main",
            "process",
            str(out),
            "--force",
            "--after",
            start.strftime("%Y-%m-%d %H:%M"),
            "--before",
            (start + timedelta(minutes=1)).strftime("%Y-%m-%d %H:%M"),
        ]
        if steps:
            cmd += ["--steps", *steps]
        print("$", " ".join(cmd[1:]), flush=True)
        status |= subprocess.run(cmd, env=env).returncode
    return status


COLUMNS = ", ".join(
    "c." + col
    for col in (
        "compound_idx rt_mean_s retention_index n_peaks prominence_sum main_ion_mass"
        " compound_name valid_candidate is_ref_ri source"
    ).split()
)


def compounds(sandbox: Path, run: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{sandbox / 'esper.sqlite'}?mode=ro", uri=True)
    df = pd.read_sql(
        f"SELECT {COLUMNS} FROM compound c JOIN measurement m USING (measurement_id)"
        " WHERE m.name = ? ORDER BY c.rt_mean_s",
        con,
        params=(run,),
    )
    con.close()
    return df


def summary(df: pd.DataFrame) -> dict:
    return {
        "compounds": len(df),
        "named": int(df.compound_name.notna().sum()),
        "valid": int((df.valid_candidate == 1).sum()),
        "valid, 0 peaks": int(((df.valid_candidate == 1) & (df.n_peaks == 0)).sum()),
        "RI refs": int((df.is_ref_ri == 1).sum()),
        "from fit": int((df.source == "fit").sum()),
    }


def label(row) -> str:
    name = row.compound_name if isinstance(row.compound_name, str) else "unnamed"
    return f"{name}{'' if row.valid_candidate == 1 else ' (invalid)'} n_peaks={row.n_peaks}"


def compare(
    before: Path, after: Path, runs: list[str], show_all: bool, tol: float
) -> None:
    for run in runs:
        a, b = compounds(before, run), compounds(after, run)
        print(f"\n## {run}")
        print(pd.DataFrame({"before": summary(a), "after": summary(b)}).to_string())
        # match by rt (each compound at most once), the largest first
        used, rows = set(), []
        for _, x in a.sort_values("prominence_sum", ascending=False).iterrows():
            cand = b[(~b.index.isin(used)) & ((b.rt_mean_s - x.rt_mean_s).abs() <= tol)]
            if len(cand):
                j = (cand.rt_mean_s - x.rt_mean_s).abs().idxmin()
                used.add(j)
                y = b.loc[j]
                changed = (
                    x.compound_name != y.compound_name
                    and not (pd.isna(x.compound_name) and pd.isna(y.compound_name))
                    or x.valid_candidate != y.valid_candidate
                    or (x.n_peaks == 0) != (y.n_peaks == 0)
                )
                if changed or show_all:
                    rows.append(
                        (
                            x.rt_mean_s,
                            f"cmp{x.compound_idx}",
                            label(x),
                            f"cmp{y.compound_idx}",
                            label(y),
                        )
                    )
            else:
                rows.append(
                    (x.rt_mean_s, f"cmp{x.compound_idx}", label(x), "-", "gone")
                )
        for j, y in b[~b.index.isin(used)].iterrows():
            rows.append((y.rt_mean_s, "-", "new", f"cmp{y.compound_idx}", label(y)))
        if not rows:
            print("no compound changed (name, validity, 0 peaks)")
            continue
        df = pd.DataFrame(
            rows, columns=["rt_s", "before", "", "after", " "]
        ).sort_values("rt_s")
        df["rt_s"] = df.rt_s.round(2)
        print(f"{len(df)} changed / gone / new (matched within {tol} s):")
        print(df.to_string(index=False))


def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("make", "process", "run"):
        s = sub.add_parser(name)
        s.add_argument("out", type=Path)
        s.add_argument("runs", nargs="+")
        if name != "make":
            s.add_argument(
                "--src", type=Path, required=True, help="a git checkout of esper"
            )
            s.add_argument(
                "--steps", nargs="+", help="esper process --steps (default: its own)"
            )
    s = sub.add_parser("compare")
    s.add_argument("before", type=Path)
    s.add_argument("after", type=Path)
    s.add_argument("runs", nargs="+")
    s.add_argument("--all", action="store_true", help="also the unchanged compounds")
    s.add_argument("--tol", type=float, default=0.5, help="rt match, s")
    s = sub.add_parser("test", help="run test files against the esper of --src")
    s.add_argument("files", nargs="+", type=Path)
    s.add_argument("--src", type=Path, required=True)
    s.add_argument("-k", help="pytest -k")
    args = p.parse_args()
    if args.cmd == "test":
        return test(args.src, args.files, args.k)
    if args.cmd == "compare":
        compare(args.before, args.after, args.runs, args.all, args.tol)
        return 0
    if args.cmd in ("make", "run"):
        make(args.out, args.runs)
    if args.cmd in ("process", "run"):
        return process(args.out, args.runs, args.src, args.steps)
    return 0


if __name__ == "__main__":
    sys.exit(main())

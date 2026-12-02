"""Where else does a compound show up? Its marker ions at the same RI in other runs.

usage: python history.py RUN RT MZ[,MZ...] [--around N | --days D | --all]
                         [--type air] [--step K] [--search 3] [--min-height 300] [--out history.csv]

RUN is the run name, RT the apex (s) in RUN; the first MZ is the main ion. RT is turned into an
RI with the RI references found in RUN (esper), and the RI back into an rt in every other run
with that run's references, so RT drift between runs does not matter. In each run the apex of
the main ion is searched within +-search s of that rt; the heights of all MZ are taken there
(baseline: 10th percentile over 10 s, on esper's baseline-removed chromatograms) and compared to
RUN's pattern (cos over the MZ): `seen` = main ion >= min-height and cos >= 0.9.

The runs are those of the esper data directory (from its first run on); runs without
chromatograms or with < 2 RI references are skipped and counted.
  --around N  (default 6) the N runs before and after RUN, all types: pollution episode?
              (several consecutive air runs, not std) or carry-over / system (std and blank too)?
  --days D    the runs of --type (default: RUN's type) from D days before RUN until RUN,
              every --step-th: temporal trend (weekly medians printed).
  --all       all runs, every --step-th per type (tanks all): was it ever seen before?
Slow on the external drive (~1-2 s per run): run --days / --all in the background.
"""

import argparse
import datetime as dt
import sys
from concurrent.futures import ThreadPoolExecutor

import common as C
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("rt", type=float)
ap.add_argument("mzs")
g = ap.add_mutually_exclusive_group()
g.add_argument("--around", type=int, default=None)
g.add_argument("--days", type=float, default=None)
g.add_argument("--all", action="store_true")
ap.add_argument("--type", default=None, help="run type for --days (default: the run's)")
ap.add_argument("--step", type=int, default=1, help="every k-th run (--days, --all)")
ap.add_argument("--search", type=float, default=3.0, help="+- s around the expected rt")
ap.add_argument("--min-height", type=float, default=300.0)
ap.add_argument("--out", default="history.csv")
ap.add_argument("-j", "--jobs", type=int, default=8)
a = ap.parse_args()
mzs = [int(x) for x in a.mzs.split(",")]
main = mzs[0]


def when(name):
    return dt.datetime.strptime(name[:11], "%y%m%d.%H%M")


REFS = C.all_references()
CHROM = {}  # run name -> chromatogram file


def calibrants(name):
    """(rt, ri) of the RI references found in the run, sorted by rt; None if < 2."""
    cal = REFS.get(name)
    return cal if cal is not None and len(cal[0]) >= 2 else None


def measure(name, rt_expected):
    w0, w1 = rt_expected - a.search - 10, rt_expected + a.search + 10
    d = C.load_chrom(path=C.DATA_DIR / CHROM[name], masses=mzs)
    w = d[(d.index > w0) & (d.index < w1)]
    if w.empty:
        return None
    y = w - w.rolling(60, center=True, min_periods=1).quantile(0.1)
    near = y[(y.index >= rt_expected - a.search) & (y.index <= rt_expected + a.search)]
    if near.empty:
        return None
    t = near[main].idxmax()
    apex = y.loc[t].clip(lower=0)
    area = y[(y.index > t - 1.2) & (y.index < t + 1.2)].clip(lower=0).sum()
    return t, apex, area


def cos(u, v):
    u, v = np.sqrt(np.clip(u, 0, None)), np.sqrt(np.clip(v, 0, None))
    n = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / n) if n else np.nan


# ------------------------------------------------------------------ the runs
all_runs = C.runs()
skipped_nochrom = all_runs.chromatogram_file.isna().sum()
all_runs = all_runs[all_runs.chromatogram_file.notna()]
CHROM.update(zip(all_runs.name, all_runs.chromatogram_file))
kind_of = dict(zip(all_runs.name, all_runs.sample_type))
names = list(all_runs.name)

# ------------------------------------------------------------------ the analysed run
this = C.run_name(a.run)
if this not in CHROM:
    C.measurement(this)  # exits with why
    sys.exit(f"{this}: no chromatograms in {C.DATA_DIR}")
cal = calibrants(this)
if cal is None:
    sys.exit(f"{this}: fewer than 2 RI references, cannot place the RT on the RI scale")
ri = float(C.rt_to_ri(a.rt, *cal))
m0 = measure(this, a.rt)
if m0 is None:
    sys.exit(f"{this}: no data around {a.rt} s")
pattern = m0[1][mzs].to_numpy(dtype=float)
print(
    f"{this}: rt {m0[0]:.1f} s -> RI {ri:.1f};  heights "
    + " ".join(f"{m}:{m0[1][m]:.0f}" for m in mzs)
)

# ------------------------------------------------------------------ the runs to scan
t_this = when(this)
if a.all:
    sel = []
    for k in set(kind_of.values()):
        runs_k = [n for n in names if kind_of[n] == k and n != this]
        sel += runs_k if k == "tank" else runs_k[:: a.step]
elif a.days is not None:
    kind = a.type or kind_of[this]
    sel = [
        n
        for n in names
        if kind_of[n] == kind
        and dt.timedelta(0) <= t_this - when(n) <= dt.timedelta(days=a.days)
        and n != this
    ][:: -a.step][::-1]
else:
    n = a.around or 6
    i = names.index(this)
    sel = names[max(0, i - n) : i] + names[i + 1 : i + 1 + n]
sel = sorted(set(sel))
print(
    f"scanning {len(sel)} runs of {C.DATA_DIR} ({skipped_nochrom} without chromatograms left out) ...",
    file=sys.stderr,
)


def scan(name):
    row = dict(run=name, kind=kind_of[name])
    try:
        c = calibrants(name)
        if c is None:
            return row | dict(status="< 2 RI references")
        rt_exp = float(C.ri_to_rt(ri, *c))
        m = measure(name, rt_exp)
    except FileNotFoundError:
        return row | dict(status="chromatogram file missing")
    except Exception as e:  # report, do not drop silently
        return row | dict(status=f"error: {e}")
    if m is None:
        return row | dict(status="no data", rt_expected=rt_exp)
    t, apex, area = m
    h = apex[mzs].to_numpy(dtype=float)
    row |= dict(status="ok", rt_expected=round(rt_exp, 1), rt=round(t, 1))
    row |= {f"h{k}": round(apex[k]) for k in mzs}
    row |= {f"area{main}": round(area[main])}
    row["cos"] = round(cos(h, pattern), 3) if len(mzs) > 1 else np.nan
    row["seen"] = bool(h[0] >= a.min_height and (len(mzs) == 1 or row["cos"] >= 0.9))
    return row


with ThreadPoolExecutor(a.jobs) as ex:
    rows = list(ex.map(scan, sel))
this_row = dict(run=this, kind=kind_of[this], status="ok", rt=round(m0[0], 1))
this_row |= {f"h{k}": round(m0[1][k]) for k in mzs} | {"cos": 1.0, "seen": True}
df = pd.DataFrame(rows + [this_row]).sort_values("run").reset_index(drop=True)
df.to_csv(a.out, index=False)

pd.set_option("display.width", 220)
pd.set_option("display.max_rows", 400)
ok = df[df.status == "ok"]
skipped = df[df.status != "ok"]
if len(skipped):
    print(f"skipped {len(skipped)}: " + ", ".join(skipped.status.value_counts().index))
cols = ["run", "kind", "rt", f"h{main}"] + [f"h{k}" for k in mzs[1:]] + ["cos", "seen"]
if a.all:
    print("\n=== per run type")
    for k, grp in ok.groupby("kind"):
        s = grp[grp.seen]
        first = s.run.iloc[0] if len(s) else "-"
        last = s.run.iloc[-1] if len(s) else "-"
        print(
            f"{k:7s} scanned {len(grp):5d}  seen {len(s):5d}  first {first}  last {last}"
            f"  max h{main} {grp[f'h{main}'].max():.0f}"
        )
    print("\n=== runs where it was seen (largest 30)")
    print(ok[ok.seen].nlargest(30, f"h{main}")[cols].to_string(index=False))
elif a.days is not None:
    ok = ok.assign(
        week=pd.to_datetime(ok.run.str[:6], format="%y%m%d").dt.to_period("W")
    )
    print(f"\n=== weekly, {ok.kind.iloc[0]} runs: median h{main}, fraction seen")
    print(
        ok.groupby("week")
        .agg(
            n=("run", "size"),
            median=(f"h{main}", "median"),
            max=(f"h{main}", "max"),
            seen=("seen", "mean"),
        )
        .round(2)
        .to_string()
    )
else:
    print()
    print(ok[cols].assign(_=np.where(ok.run == this, "<--", "")).to_string(index=False))
    air = ok[(ok.kind == "air") & (ok.run != this)]
    if len(air):
        med = air[f"h{main}"].median()
        print(
            f"\nthis run h{main} {m0[1][main]:.0f} vs median of neighbouring air {med:.0f}"
            f" (x{m0[1][main] / med:.1f})"
            if med > 0
            else f"\nneighbouring air median h{main} = 0"
        )
print(f"\nwritten {a.out}")

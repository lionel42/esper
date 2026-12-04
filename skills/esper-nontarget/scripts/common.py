"""Shared loaders for the unknown-compound search in a TOF run processed by esper.

A run is a measurement of the esper data directory (``ESPER_DATA_DIR``, default
/media/Shuttle/TOF-Data/esper), named like its h5 file (``261130.0643.air.1``):
- its compounds, their library candidates, its peaks and the RI references found in it
  are in the database of the data directory (``database:`` of its esper.yaml), opened
  read-only;
- its unit-mass chromatograms (baseline removed, the ones the detection used) are
  ``<data_dir>/chromatograms/<run>.parquet`` (``measurement.chromatogram_file``).
The targets (the compounds of substances.xlsx, imported with ``esper targets``) with their
reference rt and RI are in the same database.
"""

import os
import re
import sqlite3
import sys
import warnings
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Defaults; the daily launcher exports ESPER_DATA_DIR and SHARED when they differ on a machine
DATA_DIR = Path(os.environ.get("ESPER_DATA_DIR", "/media/Shuttle/TOF-Data/esper"))
SHARED = Path(os.environ.get("SHARED", "/shared"))
PEAKSDB = SHARED / "data" / "peaksdb"
SUBSTANCES = SHARED / "data" / "substances.xlsx"
RUN_RE = re.compile(r"^(\d{6}\.\d{4})\.([A-Za-z0-9-]+)\.\d+$")


# ---------------------------------------------------------------- database
def connect():
    """A read-only connection to the database of the data directory (one per thread)."""
    from esper import db

    return db.connect(DATA_DIR, readonly=True)


@lru_cache(None)
def _con():
    return connect()


def use_data_dir(path):
    """Read another data directory from now on (e.g. a sandbox of the skill esper-fix).

    ``ESPER_DATA_DIR=<dir>`` does the same for a whole script; this is for ``python -c``,
    where the unattended runs allow no environment variables before the command.
    """
    global DATA_DIR
    DATA_DIR = Path(path).expanduser().resolve()
    _con.cache_clear()


def link(run, cmp=None, target=None, rt=None, mass=None, text=None):
    """Markdown link that opens esper on the run at a compound, a target or an rt
    (``esper://open?dir=...&run=...&cmp=...``, see ``esper.link``). ``text`` defaults
    to ``cmp<N>``, else the target, else the run name. Give ``rt`` (and ``mass``, the
    marker ion) when there is no compound: e.g. a HIDDEN or missed compound."""
    from esper.link import make_link

    run = run_name(run)
    url = make_link(run, cmp=cmp, target=target, rt=rt, mass=mass, data_dir=DATA_DIR)
    if text is None:
        text = f"cmp{cmp}" if cmp is not None else target or run
    return f"[{text}]({url})"


def sql(query, params=(), con=None):
    return pd.read_sql(query, con or _con(), params=params)


def run_name(run):
    """The run name of a name, h5 file, .alpinac folder or chromatogram path."""
    name = Path(str(run).rstrip("/")).name
    for suffix in (".alpinac", ".h5", ".parquet"):
        name = name.removesuffix(suffix)
    return name


def runs():
    """All the measurements of the data directory, oldest first: measurement_id, name,
    sample_type, acq_datetime, chromatogram_file, n_compounds, identified (processed by
    esper process: its identification is done)."""
    return sql(
        "SELECT m.measurement_id, m.name, m.sample_type, m.acq_datetime,"
        " m.chromatogram_file, m.n_compounds,"
        " EXISTS (SELECT 1 FROM measurement_provenance p WHERE p.measurement_id ="
        " m.measurement_id AND p.part = 'identification') AS identified"
        " FROM measurement m ORDER BY m.acq_datetime, m.name"
    )


def measurement(run):
    """The measurement row of a run (a dict); exits with what esper update says about it
    if it is not in the database."""
    name = run_name(run)
    m = sql("SELECT * FROM measurement WHERE name = ?", (name,))
    if len(m):
        return m.iloc[0].to_dict()
    try:
        u = sql(
            "SELECT status, qc_status, failures, process_error FROM update_run WHERE name = ?",
            (name,),
        )
    except (sqlite3.Error, pd.errors.DatabaseError):
        u = pd.DataFrame()
    why = (
        "not seen by esper update yet"
        if u.empty
        else "esper update: " + ", ".join(f"{k} {v}" for k, v in u.iloc[0].items() if v)
    )
    sys.exit(f"{name}: not in {DATA_DIR} ({why})")


def load_run(run):
    """(compounds, peaks) of a run.

    compounds, indexed by compound_idx (the "cmp"): rt_mean_s, retention_index,
    prominence_sum, n_peaks, main_ion_mass, is_ref_ri, valid_candidate, compound_name,
    the chosen candidate (best combined score, is_best): best_spectrum, best_score
    (spectral), best_ri_diff, best_score_combined; cand1 / cand2: the first two candidates in
    spectral order as "name(score)"; edited_name: a name given by hand (GUI), else None.
    peaks: compound_idx, mass, rt_s, height, prominence, source ('extraction': found by the
    detection, its spectrum; 'fit': added by the fit)."""
    mid = int(measurement(run)["measurement_id"])
    c = sql(
        "SELECT c.compound_idx, c.rt_mean_s, c.retention_index, c.prominence_sum, c.n_peaks,"
        " c.main_ion_mass, c.is_ref_ri, c.valid_candidate, c.compound_name,"
        " b.spectrum_ref AS best_spectrum, b.score AS best_score, b.ri_diff AS best_ri_diff,"
        " b.score_combined AS best_score_combined, i.name AS edited_name"
        " FROM compound c"
        " LEFT JOIN compound_candidate b ON b.measurement_id = c.measurement_id"
        "  AND b.compound_idx = c.compound_idx AND b.is_best = 1"
        " LEFT JOIN compound_identification i ON i.measurement_id = c.measurement_id"
        "  AND i.compound_idx = c.compound_idx"
        " WHERE c.measurement_id = ?",
        (mid,),
    ).set_index("compound_idx")
    cand = sql(
        "SELECT compound_idx, rank, candidate_name, score FROM compound_candidate"
        " WHERE measurement_id = ? AND rank <= 2",
        (mid,),
    )
    for rank in (1, 2):
        k = cand[cand["rank"] == rank].set_index("compound_idx")
        c[f"cand{rank}"] = (
            k.candidate_name + "(" + k.score.round(2).astype(str) + ")"
        ).reindex(c.index)
    c["is_ref_ri"] = c.is_ref_ri.fillna(0).astype(bool)
    c["valid_candidate"] = c.valid_candidate.fillna(0).astype(bool)
    p = sql(
        "SELECT peak_idx, compound_idx, mass, rt_s, height, prominence, source FROM peak"
        " WHERE measurement_id = ?",
        (mid,),
    ).set_index("peak_idx")
    return c, p


def cmp_spec(p, ids, value="height"):
    """Spectrum {unit mass: summed height} of the detected peaks of compounds (the
    spectrum esper matched to the libraries: the heights of the peaks)."""
    q = p[p.compound_idx.isin(list(ids)) & (p.source == "extraction")]
    return q.groupby(q["mass"].round().astype(int))[value].sum().to_dict()


def chrom_path(run):
    m = measurement(run)
    if not m.get("chromatogram_file"):
        sys.exit(f"{m['name']}: no chromatograms in {DATA_DIR}")
    return DATA_DIR / m["chromatogram_file"]


def load_chrom(run=None, path=None, masses=None):
    """Unit-mass chromatograms of a run (index rt in s, columns int unit masses), baseline
    removed by esper. ``path``: a chromatogram file (e.g. from runs().chromatogram_file)."""
    if path is None:
        path = chrom_path(run)
    cols = None if masses is None else [str(m) for m in masses]
    d = pd.read_parquet(path, columns=cols)
    d = d[[k for k in d.columns if str(k).isdigit()]]
    d.columns = d.columns.astype(int)
    return d


# ---------------------------------------------------------------- retention index
def run_references(run):
    """The RI references found in a run: name, compound_idx, rt_s, score, ri (sorted by rt)."""
    from esper.retention_index import run_references as refs

    return refs(_con(), int(measurement(run)["measurement_id"]))


def all_references():
    """{run name: (rt_s, ri) arrays sorted by rt} of the RI references found in every run."""
    d = sql(
        "SELECT m.name AS run, r.rt_s, x.ri FROM measurement_ri_reference r"
        " JOIN measurement m USING (measurement_id) JOIN ri_reference x ON x.name = r.name"
        " ORDER BY m.name, r.rt_s"
    )
    return {
        k: (g.rt_s.to_numpy(float), g.ri.to_numpy(float)) for k, g in d.groupby("run")
    }


def rt_to_ri(rt, rt_refs, ri_refs):
    """RI of rt from the references of a run (interpolated, extrapolated beyond, as esper)."""
    from esper.targets import interp_extrapolate

    return interp_extrapolate(rt, rt_refs, ri_refs)


def ri_to_rt(ri, rt_refs, ri_refs):
    from esper.targets import interp_extrapolate

    return interp_extrapolate(ri, ri_refs, rt_refs)


# ---------------------------------------------------------------- targets
def is_hydrocarbon(formula):
    f = str(formula).replace(" ", "")
    return bool(re.fullmatch(r"(C\d*|H\d*)+", f)) and "C" in f and "H" in f


@lru_cache(None)
def load_targets():
    """The targets of the data directory (imported from substances.xlsx with esper targets).

    Returns (DataFrame indexed by name with rt (rt_ref_s: rt in the reference run, NaN if
    none), ri (from rt, between the RI references; NaN without rt), formula, chemical_name,
    hc; {alias: name})."""
    t = sql(
        "SELECT name, rt_ref_s AS rt, ri, formula, chemical_name FROM target"
    ).set_index("name")
    t.loc[~(t.rt > 0), ["rt", "ri"]] = np.nan
    t["hc"] = t.formula.map(is_hydrocarbon)
    aliases = dict(sql("SELECT alias, name FROM target_alias").itertuples(index=False))
    return t, aliases


def aliases_of():
    """{target name: [its aliases]}."""
    out = {}
    for al, name in load_targets()[1].items():
        out.setdefault(name, []).append(al)
    return out


@lru_cache(None)
def sheet_comments():
    """{target name: Comment column of substances.xlsx} (not imported into esper)."""
    sub = pd.read_excel(SUBSTANCES, sheet_name="all")
    sub = sub.dropna(subset=["Compound name (Gcwerks)", "Comment"])
    return dict(
        zip(
            sub["Compound name (Gcwerks)"].astype(str).str.strip(),
            sub["Comment"].astype(str),
        )
    )


def fit_rt(c, targets, span=40.0, min_anchors=3):
    """Local RT correction in seconds, separately for hydrocarbons and others (fallback
    when a run has too few RI references).

    Anchors = confidently identified compounds (valid, spectral score > 0.98) that are
    targets with a reference rt. The offset is not linear, so for every target the
    predicted rt is its reference rt + the median offset of same-class anchors within
    +-span s (or the min_anchors nearest ones).
    Returns (targets with 'rt_pred' and 'rt_unc', anchors DataFrame).
    """
    good = c[c.valid_candidate & (c.best_score > 0.98)]
    ref = targets.dropna(subset=["rt"])
    rows = [
        dict(
            name=r.compound_name,
            cmp=i,
            hc=bool(ref.hc[r.compound_name]),
            ref_rt=ref.rt[r.compound_name],
            rt=r.rt_mean_s,
            d=r.rt_mean_s - ref.rt[r.compound_name],
        )
        for i, r in good.iterrows()
        if r.compound_name in ref.index
    ]
    anch = pd.DataFrame(rows)
    # drop gross outliers (wrong label or wrong sheet value): > 10 s from class neighbours
    keep = []
    for _, a in anch.iterrows():
        nb = anch[
            (anch.hc == a.hc)
            & (anch["name"] != a["name"])
            & ((anch.ref_rt - a.ref_rt).abs() < 80)
        ]
        keep.append(len(nb) == 0 or abs(a.d - nb.d.median()) < 10)
    anch["used"] = keep
    ref = ref.copy()
    pred, unc = [], []
    for _, r in ref.iterrows():
        a = anch[(anch.hc == r.hc) & anch.used]
        if a.empty:
            a = anch[anch.used]
        near = a[(a.ref_rt - r.rt).abs() < span]
        if len(near) < min_anchors:
            near = a.iloc[(a.ref_rt - r.rt).abs().argsort()[:min_anchors]]
        pred.append(r.rt + near.d.median())
        unc.append(near.d.std() if len(near) > 1 else np.nan)
    ref["rt_pred"], ref["rt_unc"] = pred, unc
    return ref, anch


# ---------------------------------------------------------------- library spectra
def _read_jdx(f):
    txt = f.read_text(errors="ignore")
    parts = txt.split("##PEAK TABLE=(XY..XY)")
    if len(parts) < 2:
        return None
    s = defaultdict(float)
    for x, y in re.findall(
        r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)",
        parts[1].split("##END")[0],
    ):
        s[int(round(float(x)))] += float(y)
    return dict(s)


def _read_txt(f):
    """Fragment file of myriam_ei, read like esper.libraries.read_alpinac_fragments:
    whitespace-separated, '#' header comments, unassigned peaks (compound_bin -1) dropped."""
    d = pd.read_csv(f, sep=r"\s+", comment="#")
    d = d[d["compound_bin"] != -1]
    return d.groupby(d["mass"].round().astype(int))["area"].sum().to_dict() or None


@lru_cache(None)
def load_spectra():
    """{name: {source: {mz: intensity}}}. Sources: nist (peaksdb nist_db, esper's nist_ei),
    mygu (myriam_ei), and the wider nist_CH, nist_CHON, nist_CF, nist_CHF (not matched by esper)."""
    spectra = {}
    for f in (PEAKSDB / "nist_db").glob("*.jdx"):
        if s := _read_jdx(f):
            spectra.setdefault(f.stem, {})["nist"] = s
        else:
            print(f"warning: no peaks read from {f}", file=sys.stderr)
    for f in (PEAKSDB / "myriam_ei").glob("*.txt"):
        try:
            s = _read_txt(f)
        except Exception as e:  # report, do not drop silently
            print(f"warning: cannot read {f}: {e}", file=sys.stderr)
            continue
        if s:
            spectra.setdefault(f.stem, {})["mygu"] = s
    for sub in ["nist_CH", "nist_CHON", "nist_CF", "nist_CHF"]:
        for f in (PEAKSDB / sub).glob("*.jdx"):
            if s := _read_jdx(f):
                spectra.setdefault(f.stem.split("-", 1)[-1], {})[sub] = s
            else:
                print(f"warning: no peaks read from {f}", file=sys.stderr)
    return spectra


def cos(a, b, mz_min=25, mz_range=None):
    """Cosine on sqrt intensities. mz_range=(lo, hi) restricts to marker ions."""
    ks = [k for k in set(a) | set(b) if k >= mz_min]
    if mz_range:
        ks = [k for k in ks if mz_range[0] <= k <= mz_range[1]]
    va = np.sqrt([max(a.get(k, 0), 0) for k in ks])
    vb = np.sqrt([max(b.get(k, 0), 0) for k in ks])
    if not ks or va.sum() == 0 or vb.sum() == 0:
        return np.nan
    return float(va @ vb / np.linalg.norm(va) / np.linalg.norm(vb))


def libsearch(spec, n=6, **kw):
    out = []
    for name, d in load_spectra().items():
        for src, v in d.items():
            c = cos(spec, v, **kw)
            if c == c:
                out.append((c, f"{name}[{src}]"))
    return sorted(out, reverse=True)[:n]


def ref_spectra(names):
    S = load_spectra()
    return {
        f"{n}[{k}]": s
        for n in names
        if isinstance(n, str) and n in S
        for k, s in S[n].items()
    }


def fmt_spec(spec, n=8):
    items = sorted(spec.items(), key=lambda kv: -kv[1])[:n]
    if not items:
        return ""
    top = items[0][1]
    return " ".join(f"{m}({v / top * 100:.0f})" for m, v in items)

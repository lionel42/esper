"""Step 1: triage the N largest compounds of a run.

usage: python triage.py RUN [--top 200] [--ri-win 8] [--out triage.csv] [--txt triage.txt] [--only-flagged]

RUN is the run name (261130.0643.air.1). Matching is done in retention index (RI), as esper
does: the RI of a compound is its rt interpolated between the RI references found in the run
(extrapolated beyond the first / last), the RI of a target its reference rt interpolated
between the reference rts of the same references. dRI = compound - target; esper identifies
a compound if the spectral score of its candidate is >= 0.9 and |dRI| < 10.

For each compound prints: name, scores, validity, spectrum (heights of its detected peaks),
flags, and the targets whose RI is within --ri-win, with spectral cosine to the compound alone
and to the +-1 s cluster.
"""

import argparse
import sys

import common as C
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--top", type=int, default=200)
ap.add_argument("--ri-win", type=float, default=8.0)
ap.add_argument("--out", default=None)
ap.add_argument("--only-flagged", action="store_true")
ap.add_argument(
    "--txt",
    default=None,
    help="write the printed report to this file instead of stdout",
)
args = ap.parse_args()
if args.txt:
    sys.stdout = open(args.txt, "w")

c, p = C.load_run(args.run)
ref, _ = C.load_targets()
ref = ref.dropna(subset=["ri"])
alias_of = C.aliases_of()

found = C.run_references(args.run)
print(
    f"RI references found in run ({len(found)}): "
    + " ".join(f"{r.name}@{r.rt_s:.0f}={r.ri:.0f}" for r in found.itertuples())
)
expected = C.sql("SELECT name FROM ri_reference WHERE enabled = 1").name
missing = sorted(set(expected) - set(found.name))
if missing:
    print(f"  NOT found: {', '.join(missing)}")
print(
    "  -> check that each reference is the right peak; a wrong or missing reference distorts the RI locally."
)
# how well does RI work in this run: dRI of confident ids
conf = c[c.valid_candidate & (c.best_score > 0.98) & ~c.is_ref_ri]
d = np.array(
    [
        r.retention_index - ref.loc[r.compound_name, "ri"]
        for r in conf.itertuples()
        if r.compound_name in ref.index
    ]
)
if len(d):
    print(
        f"dRI of {len(d)} confident ids: median {np.median(d):+.1f}, 90% within +-{np.percentile(np.abs(d), 90):.1f}"
    )
else:
    print(
        "dRI: no confident ids in this run -> RI cannot be checked, be careful with dRI"
    )

NOISE = {
    "N2",
    "O2",
    "Ar+O2",
    "Ar+N2",
    "N2+O2",
    "CO2-A",
    "CO2-B",
    "H2O",
    "NO-A",
    "NO-B",
    "Kr",
    "Xe-A",
    "Xe-B",
}
PFC_MARKERS = {119, 131, 169, 219}

top = c.sort_values("prominence_sum", ascending=False).head(args.top)
rows = []
for i, r in top.iterrows():
    s1 = C.cmp_spec(p, [i])
    clus = c[(c.rt_mean_s - r.rt_mean_s).abs() < 1.0].index.tolist()
    s2 = C.cmp_spec(p, clus)
    name = r.compound_name if isinstance(r.compound_name, str) else None
    flags = []
    if name is None:
        flags.append("unnamed")
    elif not r.valid_candidate:
        flags.append("invalid")
    if not (r.best_score >= 0.9):
        flags.append("lowscore")
    if r.n_peaks <= 2:
        flags.append("few_ions")
    if name in NOISE:
        flags.append("bg")
    if isinstance(r.edited_name, str):
        flags.append(f"edited={r.edited_name}")
    # RI consistency of the name
    if name in ref.index and not r.is_ref_ri:
        dri = r.retention_index - ref.loc[name, "ri"]
        if abs(dri) > 10:
            flags.append(f"label_dRI={dri:+.0f}")
    # perfluoro names without perfluoro marker ions
    if (
        s1
        and any(
            k in str(name)
            for k in ("C6F14", "C5F12", "C4F10", "CF4", "NOVEC", "H-1301")
        )
        and name != "CF4"
    ):
        if not (
            PFC_MARKERS & set(k for k, v in s1.items() if v > 0.05 * max(s1.values()))
        ):
            flags.append("pfc_label_without_markers")
    # Br isotope hints not explained by the name
    for a_, b_, tag in [(94, 96, "CH3Br?"), (79, 81, "Br?")]:
        if (
            s1
            and s1.get(a_, 0) > 0.2 * max(s1.values())
            and 0.7 < s1.get(b_, 0) / max(s1.get(a_, 1), 1) < 1.3
            and "Br" not in str(name)
        ):
            flags.append(tag)
    near = ref[(ref.ri - r.retention_index).abs() < args.ri_win].copy()
    near["dri"] = r.retention_index - near.ri
    cands = []
    for tname, nr in near.sort_values("dri", key=abs).iterrows():
        rs = C.ref_spectra([tname] + alias_of.get(tname, []))
        assigned = c[
            (c.compound_name == tname) & ((c.retention_index - nr.ri).abs() < 10)
        ]
        tag = f"=cmp{assigned.index[0]}" if len(assigned) else ""
        if rs:
            k, v = max(rs.items(), key=lambda kv: np.nan_to_num(C.cos(s1, kv[1])))
            cands.append(
                f"{tname}{tag} dRI{nr['dri']:+.1f} cos{C.cos(s1, v):.2f}/{C.cos(s2, v):.2f}"
            )
        else:
            cands.append(f"{tname}{tag} dRI{nr['dri']:+.1f} nospec")
    rows.append(
        dict(
            cmp=i,
            rt=round(r.rt_mean_s, 2),
            ri=round(r.retention_index, 0),
            prom=r.prominence_sum,
            label=name,
            score=round(r.best_score, 3),
            dri=round(r.best_ri_diff, 1),
            valid=bool(r.valid_candidate),
            first=r.cand1,
            second=r.cand2,
            ms=C.fmt_spec(s1),
            cluster=",".join(map(str, clus)),
            flag=" ".join(flags),
            near_refs=" | ".join(cands),
        )
    )

df = pd.DataFrame(rows)
if args.out:
    df.to_csv(args.out, index=False)
if args.only_flagged:
    # background gases (N2, O2, Ar, CO2, H2O, NO, Kr, Xe) are hidden unless they carry another flag
    # a name far from its target RI (label_dRI) stays visible: it is a mislabel candidate
    show = df[df["flag"].str.replace(r"\bbg\b", "", regex=True).str.strip() != ""]
    show = show[
        ~(
            show["flag"].str.contains(r"\bbg\b")
            & ~show["flag"].str.contains("invalid|lowscore|Br|label_dRI")
        )
    ]
else:
    show = df
print(f"\n{len(show)} of {len(df)} compounds shown")
for r in show.to_dict("records"):
    print(
        f"\n[{r['cmp']}] rt {r['rt']} RI {r['ri']:.0f} prom {r['prom']:.3g}  name={r['label']}"
        f" (score {r['score']}, dRI {r['dri']}, valid={r['valid']})  {r['flag']}"
    )
    print(f"   cand: {r['first']} {r['second']}   cluster+-1s: {r['cluster']}")
    print(f"   ms:   {r['ms']}")
    if r["near_refs"]:
        print(f"   refs: {r['near_refs']}")

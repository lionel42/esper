"""Is a compound a target (in substances.xlsx, imported into esper), does it have a reference
rt / RI, and does it have a spectrum?

usage: python sheet_status.py "name1;name2;..."   (names, aliases or chemical names; case-insensitive)
       python sheet_status.py --near RI [RI ...]   (all targets within +-10 RI, incl. Mr_/Ms_/CxHy-a placeholders)

The targets are those of the esper database (esper targets, from substances.xlsx; `meta`
targets_imported_at says when). For each name prints: target name, matched by (name / alias /
chemical name), reference rt, RI, formula, comment (substances.xlsx), and which peaksdb sources
hold a spectrum under the target name or any alias.
Used to decide the category of a finding (see SKILL.md step 5):
  NOT A TARGET  -> NEW compound for the sheet
  target, no rt or no spectrum -> KNOWN, esper cannot name it (library/sheet gap)
  target with rt and spectrum  -> KNOWN, esper mislabelled or hid it
"""

import re
import sys

import common as C


def norm(s):
    return re.sub(r"[\s,\-()]", "", str(s)).lower()


if len(sys.argv) < 2:
    sys.exit(__doc__)

targets, aliases = C.load_targets()
alias_of = C.aliases_of()
S = C.load_spectra()
Snorm = {norm(k): k for k in S}
try:
    comments = C.sheet_comments()
except Exception as e:  # report, do not drop silently
    print(f"warning: no comments from {C.SUBSTANCES}: {e}", file=sys.stderr)
    comments = {}
imported = C.sql("SELECT value FROM meta WHERE key = 'targets_imported_at'").value
print(
    f"targets of {C.DATA_DIR} ({len(targets)}), imported"
    f" {imported.iloc[0] if len(imported) else '?'} from {C.SUBSTANCES}"
)


def spectra_of(name):
    names = [name] + alias_of.get(name, [])
    chem = targets.chemical_name.get(name)
    if isinstance(chem, str):
        names.append(chem)
    return sorted({s for n in names if norm(n) in Snorm for s in S[Snorm[norm(n)]]})


if sys.argv[1] == "--near":
    ri = targets.dropna(subset=["ri"])
    for x in map(float, sys.argv[2:]):
        d = ri[(ri.ri - x).abs() <= 10].copy()
        d["dRI"] = x - d.ri
        print(f"--- targets within +-10 RI of {x:.0f} (dRI = sample - target)")
        for name, r in d.sort_values("dRI", key=abs).iterrows():
            spec = "spec" if spectra_of(name) else "nospec"
            print(
                f"   {name:28s} RI {r.ri:6.1f}  dRI {r.dRI:+5.1f}  {str(r.formula):14s} {spec}"
            )
    sys.exit()

by_norm = {}
for name, r in targets.iterrows():
    by_norm.setdefault(norm(name), []).append((name, "name"))
    if isinstance(r.chemical_name, str):
        by_norm.setdefault(norm(r.chemical_name), []).append((name, "chemical name"))
for al, name in aliases.items():
    by_norm.setdefault(norm(al), []).append((name, "alias"))

for q in [k.strip() for k in sys.argv[1].split(";") if k.strip()]:
    hits = {}  # one line per target, by the first way it matched
    for name, how in by_norm.get(norm(q), []):
        hits.setdefault(name, how)
    hits = list(hits.items())
    if not hits:
        spec = Snorm.get(norm(q))
        print(f"{q:28s} NOT A TARGET   spectrum: {list(S[spec]) if spec else 'none'}")
        continue
    for name, how in hits:
        r = targets.loc[name]
        has_rt = r.rt > 0
        print(
            f"{q:28s} target '{name}' (by {how})  rt {r.rt if has_rt else 'none'}  "
            f"RI {r.ri:.0f}  formula {r.formula}  spectrum: {spectra_of(name) or 'none'}"
            f"  comment: {comments.get(name, '')[:60]}"
        )

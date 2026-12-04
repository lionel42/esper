---
name: esper-nontarget
description: Find compounds that esper missed or misidentified in one TOF run (by default the newest not-yet-analysed air run) of the esper data directory /media/Shuttle/TOF-Data/esper (compounds, candidates and peaks in its database, unit-mass chromatograms in its chromatograms/ folder), using the targets of substances.xlsx (reference rt / RI), the spectra in /shared/data/peaksdb, and NNLS deconvolution of the traces; puts each finding in context for its run type (air - pollution episode and trend over neighbouring runs; tank - seen before anywhere) and reports suspected bugs of the processing software as hand-offs for a fix. Use when asked to check a run for unidentified, misidentified or interesting compounds.
---

# Unknown-compound search in a TOF run processed by esper

Goal: from the N largest compounds (default 200, by `prominence_sum`) of one run,
report the ones that are **real and not (correctly) identified**, not noise and not
fragments of an identified compound. Give each a conclusion, a confidence and the evidence,
its context for the run type (step 4), and report what looks like a bug of the processing
software (step 6).

**Where the data is.** The runs are processed by esper (`~/gitlabs/esper`): `esper update` (cron)
checks, calibrates and makes the chromatograms of each new h5 file of `/media/Shuttle/TOF-Data/<year>/`,
imports it into the data directory **`/media/Shuttle/TOF-Data/esper`**, and `esper process` finds its
peaks, groups them into compounds and identifies them (suspect screening). Its `esper.yaml` holds the
settings (`processing:`, `update:`) and the path of the database (`database:`,
`/shared/data/esper_update.sqlite`). A run is named like its h5 file (`<yymmdd>.<hhmm>.<type>.<n>`,
types air / std / tank / blank / …, ~16 per day); the scripts take that **run name** (`RUN`).
- database, per run (`measurement`): `compound` (the "cmp" = `compound_idx`: rt, RI, name, valid),
  `compound_candidate` (3 library candidates, the chosen one `is_best`), `peak` (its peaks per unit mass:
  `source` extraction = detected, fit = added by the fit), `measurement_ri_reference` (the RI references found);
  for all runs: `target`, `target_alias` (substances.xlsx, imported with `esper targets`), `ri_reference`,
  `update_run` (what esper update did with each h5 file: done / bad / failed and why).
- chromatograms: `<data_dir>/chromatograms/<run>.parquet` (unit masses, baseline removed, esper's mass calibration).
- the scripts read all this read-only through `common.py` (`C.load_run`, `C.load_chrom`, `C.load_targets`,
  `C.run_references`, `C.runs`, `C.sql`).

**Paths.** The paths above are defaults. If the environment variables `ESPER_NONTARGET_DIR`
(findings log), `ESPER_DATA_DIR` (esper data directory) or `SHARED` (substances.xlsx, peaksdb) are set —
the daily launcher sets them and repeats them in the prompt — use those instead. The scripts already honor them.
The launcher also gives `prs.json`, the pull requests of esper on GitHub (`gh pr list`: state, comments,
reviews). Run by hand, get the same with
`gh pr list --repo lionel42/esper --state all --json number,url,state,headRefName,mergedAt,closedAt,comments,latestReviews`.

### 0. Choose the run and load the findings log (always)
- **Findings log** (Claude's own memory for this skill, outside the skill):
  `~/.local/share/esper/nontarget/findings.md` (curated open issues, library/sheet issues,
  settled questions, unexplained peaks, episodes), `processing_issues.md` (suspected software bugs,
  step 6) and `runs.csv` (one line per analysed run), all in `~/.local/share/esper/nontarget/`.
  Read them before starting. Do not re-investigate what is listed under "Settled"; check the
  "Open issues" RIs first, and whether the open processing issues are still there.
- **No run given** → do not ask. Take the newest **air** run that esper has processed (identified)
  and that is not yet in `runs.csv`:
  ```
  /home/coli/envs/tof-refactor/bin/python ~/.claude/skills/esper-nontarget/scripts/pick_run.py
  ```
  It prints the run name. Say which run you picked at the top of the reply.
  If the user names a date or "today", add `--date yymmdd` / `--date today`.
- **The run type sets the strategy** (`--type tank` picks the newest un-analysed tank run):
  | type | what to look for | context (step 4) |
  |---|---|---|
  | **air** (default) | a new substance, a pollution episode, a missed / misnamed compound | neighbouring runs (episode?) and the trend over weeks |
  | **tank** | every substance of the tank, identified one by one (steps 1–3, 5) | was it seen before anywhere (any run type)? No trend |
  | **std** | nothing: a standard always holds the same compounds, do not search it for new ones | only as a comparison for air/tank (step 3, step 4) |
  If asked to analyse a std run anyway, only compare it to the previous std runs
  (`history.py ... --days 14 --type std` on its large peaks and on anything not in the previous std):
  a compound that appears in a std is contamination or a carry-over (→ step 6 if it is the software).
  blank / labair / tert runs: only when asked, treated like tank (seen before?).

Scripts are in `~/.claude/skills/esper-nontarget/scripts/` (below: `$S`) and run with
`/home/coli/envs/tof-refactor/bin/python` (below: `python`; the environment of esper). **Write both out
in full in every command** (`/home/coli/envs/tof-refactor/bin/python ~/.claude/skills/esper-nontarget/scripts/triage.py ...`):
the daily unattended run only allows Bash commands that start with `/home/coli/envs/tof-refactor/bin/python`,
plus `ls`/`head`/`tail`/`grep`/`wc`/`date`, and no shell variables, `cd`, loops or pipes into other programs.
Run them **from a scratch directory** (they write png/csv to the cwd; in the daily run the cwd
already is a fresh work directory under `~/.local/share/esper/nontarget/work/`), passing the run
name as first argument. `common.py` holds the loaders; for ad-hoc analysis use
`/home/coli/envs/tof-refactor/bin/python -c "import common as C; c, p = C.load_run('RUN'); ..."` (the daily
run sets `PYTHONPATH` to the scripts folder; interactively, add `import sys; sys.path.insert(0, "<scripts folder>")`).
Any other query: `C.sql("SELECT ... FROM ... WHERE ...", (params,))` (read-only).

## Procedure

### 1. Triage (always)
```
python $S/triage.py RUN --top 200 --only-flagged --out triage.csv --txt triage.txt
```
- **Work in retention index (RI), not seconds.** RI is a modified Kováts index: rt interpolated
  piecewise-linearly between the RI references found in the run (`ri_reference` of the database:
  Kr 25, Xe-A 75, Xe-B 175 (second Xe peak), ethane 200, propane 300, CFC-12 350, n-butane 400,
  CFC-11 480, n-pentane 500, CH2Cl2 543, n-hexane 600, n-heptane 700, benzene 727, octane 800,
  toluene 850, ethylbenzene 1050, mp-xylene 1150, o-xylene 1180; HFC-365mfc, nonane, decane,
  undecane disabled; `esper ri-refs list /media/Shuttle/TOF-Data/esper`), **extrapolated** linearly
  before the first and after the last. A reference is found as the compound whose best spectral
  candidate is that reference with score > 0.95; it is then named after it, `is_ref_ri`.
  The RI of a compound is `compound.retention_index`; the RI of a target (`target.ri`) is its
  reference rt (`target.rt_ref_s`, the `PeakID 240312.2257_w_conversion …` column of substances.xlsx)
  interpolated between the reference rts of the same references (`C.load_targets()`). This absorbs
  rt drift and the non-linear offsets between the sheet and the current method.
- **How esper names a compound** (suspect screening, `processing: suspect:` of esper.yaml): its spectrum
  is the heights of its detected peaks (`C.cmp_spec`); it is matched (cosine) against the spectra of
  `nist_ei` (peaksdb `nist_db`, source `nist`) and `mygu` (peaksdb `myriam_ei`), only those of **targets
  with a reference rt** and their aliases (`targets_only`); the 3 best are `compound_candidate` (rank by
  spectral score). Each gets the RI of its target and `ri_diff` = compound RI − target RI;
  `score_combined` = score × max(0, 1 − |ΔRI|/100) (× 0.9 without RI). The chosen candidate (`is_best`)
  has the highest `score_combined` and names the compound; **valid** if its spectral `score` ≥ 0.9 and
  |ΔRI| < 10. A compound without any candidate has no name (`unnamed`).
- The header prints the references found in the run, those **not found**, and the ΔRI spread of confident
  ids (261110.1001.std.5: median −0.2, 90 % within ±5.9). If a reference is missing or is the wrong peak,
  RI is distorted between its neighbours: check this first, fix before trusting ΔRI.
- For each flagged compound: name, spectral score, ΔRI of the chosen candidate, validity, the first two
  candidates by spectral score, spectrum, flags, and targets within ±8 RI with `cos alone / cos ±1 s cluster`
  (`=cmpN` means that target is already the name of compound N).
- Flags: `unnamed`, `invalid`, `lowscore` (spectral score < 0.9), `few_ions`, `label_dRI=` (the name is
  > 10 RI from its target, i.e. likely wrong), `edited=` (named by hand in the GUI: `compound_identification`),
  `pfc_label_without_markers`, `CH3Br?`/`Br?` (1:1 isotope pairs).
- Targets without a reference rt (e.g. methylcyclopentane, 2,3-dimethylbutane) have no RI, are never
  candidates and never appear as refs: rely on the spectrum and say the RI could not be checked.
Read the whole triage.txt. Sort compounds into: (a) background/ghost (N2, O2, Ar, CO2, H2O, NO,
single ion, Ar ghost at m/z 40), (b) fragment of a neighbouring identified compound,
(c) right name but flagged invalid, (d) candidate missed/misnamed → step 2.

### 2. Resolve candidates on the traces
- `python $S/deconv.py RUN RT [RT...]` groups ions by apex time (0.25 s) and library-searches
  each group. Use it to see how many components are under a peak.
- `python $S/nnls_fit.py RUN RT "name[src];name[src];..." [half]` fits library spectra
  scan by scan. Include every identified neighbour within ±5 s plus your hypotheses.
  A good model leaves **< ~10 %** under-fit (and < ~20 % abs residual) and each component has a
  sensible apex.
  Library-search the residual: that is how hidden compounds show up
  (e.g. 2,2-dimethylbutane under CFC-113, methylcyclopentane next to 3-methylpentane).
  Sources: `nist`, `mygu` (myriam_ei, own instrument), `nist_CH`, `nist_CHON`, `nist_CF`, `nist_CHF`
  (the last four are wider NIST extracts that esper does not match: a hit there alone is a NEW candidate).
- For co-elution, score on **marker ions** only: `C.cos(spec, ref, mz_range=(78, 97))` for
  CH3Br; 119/131/169/219 for perfluoroalkanes; M⁺ and isotope ratios (Cl 3:1, Cl2 9:6:1, Br 1:1).
- Sum adjacent split compounds (apex within ~0.5 s) before matching: `C.cmp_spec(p, [i, j])`.
- For candidates without a peaksdb spectrum (target names like `C8H18-a`, `Mr_*`, `Ms_*`),
  accept on RI + formula consistency (M⁺, class) and say so.

### 3. Before claiming a new co-eluting compound from "extra" ions
Check whether the ions are fragments of the identified compound whose ratio drifts with the
instrument state:
```
python $S/ratio_trend.py RT REF_MZ MZ1,MZ2 --out trend.csv     # all tanks + 160 air + 60 std runs; run in background
```
If air, std and tank of the same period share the ratio and it steps by date → instrument
fragmentation, not a compound. Only a ratio that scatters between neighbouring air runs (and
not in std/tank) supports a co-eluter. Never decide from a single standard measured at another date.

### 4. Context in other runs, by run type (always, for every real finding)
For every real finding (anything that will be in the main table or "Unexplained"), follow it
into other runs of the data directory. `history.py` turns the apex into an RI with this run's references
and back into an rt in each other run with that run's references, so rt drift does not matter; it measures
the marker ions there and compares their pattern with this run (`cos`; `seen` = main ion ≥ 300 counts and cos ≥ 0.9).
Give 2–4 marker ions, the most specific first (not 43/57/69 alone if anything better exists).
```
python $S/history.py RUN RT MZ1,MZ2,MZ3 --around 6                     # 6 runs before / after, all types (seconds)
python $S/history.py RUN RT MZ1,MZ2,MZ3 --days 60 --step 3 --out t.csv   # trend, runs of this type (~1 min)
python $S/history.py RUN RT MZ1,MZ2,MZ3 --all --step 10 --out a.csv      # ever seen? all runs, all tanks (background)
```
- **air**: always `--around`, and `--days 60 --step 3` for NEW / unexplained findings and for
  anything with an episode. Say which of these it is:
  - **episode / pollution event**: much higher (×3 or more) in this and a few consecutive air runs than in
    the air runs before and after, not in std → give its start / end run and the factor; check whether
    other compounds rise in the same runs (`--around` on the large compounds of `triage.csv` at the
    same runs): several compounds together = an air mass / source, one alone = a single emission.
  - **also in std / blank** at a similar height → carry-over or system contamination, not air.
  - **always there**: `seen` in nearly every air run, flat → a background compound esper keeps missing.
  - **trend**: weekly medians of `--days` rising / falling / first appearance (date of the first `seen`).
- **tank**: no trend. For every substance of the tank that is not identified correctly, `--all --step 10`:
  was it seen before, in which run types, first / last run? "Never seen before anywhere" is the
  strong claim; say if the scan was subsampled (`--step`) and can have missed short episodes, and that it
  only covers the runs of the data directory (`C.runs()`: the first one is its start).
- **std**: see step 0.
- A finding that is a software problem (e.g. present in all runs but named in none) also goes to step 6.

### 5. Classify every finding against the targets (always, before the report)
The user's question is: *is this a known compound esper got wrong, or something new
that is not in substances.xlsx?* Answer it explicitly for every finding:
```
python $S/sheet_status.py "name1;name2;..."    # a target? by name/alias/chemical name; rt, RI, spectrum, comment
python $S/sheet_status.py --near RI [RI ...]   # every target (incl. Mr_/Ms_/CxHy-a placeholders) within ±10 RI
```
The targets are those imported into the database (`esper targets`; the header says when). If substances.xlsx
was changed since, say so: the import is behind.
Use exactly one of these categories (label them by name in the report):
- **MISLABELLED**: the compound is a target with a reference rt and a spectrum. esper gave
  this peak (or its largest part) another name. Fix: matching/RI.
- **HIDDEN**: the compound is a target with a reference rt and a spectrum. It co-elutes under a peak that
  esper named (correctly) after another compound, so only one is reported. Fix: deconvolution.
- **IN SHEET, CANNOT BE NAMED**: a target but without a reference rt or without a spectrum
  (incl. placeholders like `C7H16-a`, `CxFy-a`, `Mr_*`/`Ms_*` with a compatible formula ±10 RI).
  esper can never validate it, so a mislabel or "invalid" is unavoidable. Fix: add rt /
  spectrum. Give the proposed identity of a placeholder if the spectrum supports one.
- **NEW (not in sheet)**: no target by name, alias or chemical name, **and** `--near` shows no
  target or placeholder with a compatible formula within ±10 RI. Only this category means
  "add a new compound to the sheet". Say how sure the identity is (exact compound vs class only).
Confidence is reported twice: in the category (is it really absent from / present in the sheet) and in
the identity (is it really that compound). Never call something new from a name lookup alone:
isomer names (2,4-dimethylpentane) are often in the sheet as placeholders (C7H16-a).

### 6. Processing problems: hand-offs for a fix in the code (always)
Separate what is wrong in the **data** (sheet rt, missing / contaminated spectrum: "library/sheet
issues", fixed by editing substances.xlsx or peaksdb, then `esper targets`) from what is wrong in the
**software**: esper did something it should not have, given its inputs. Typical software problems:
- detection / grouping: a clear peak with no compound; one compound split in pieces (apex < 0.5 s apart);
  two compounds with different apexes grouped into one; a peak cut at a window edge;
- spectral matching: a target with a spectrum in `nist_db`/`myriam_ei` and a reference rt never appears as a
  candidate (library not loaded, name / alias not resolved); scores that do not match `C.cos` on the same spectrum;
- RI: a reference assigned to the wrong peak (RI jumps around it, ΔRI of confident ids shifted locally),
  a reference not found although its peak is there;
- best candidate / validation: a candidate with better `score_combined` not chosen; valid / invalid
  inconsistent with score ≥ 0.9 and |ΔRI| < 10;
- rules (noise merge, saturation, unfitted single peaks): a real compound merged into a neighbour
  (e.g. its marker ions inside another cmp), a whole region swallowed by a saturated peak;
- fit: peaks of the fit (`peak.source = 'fit'`) at the wrong place or with absurd areas;
- esper update: runs that failed or were wrongly left out:
  `python -c "import common as C; print(C.sql('SELECT name, status, qc_status, qc_message, failures, process_error FROM update_run WHERE status != ?', ('done',)).to_string())"`
  (a `bad` run with a usable chromatogram, a step that keeps failing, a run processed only until `rt_stop_s`).
Only report it when the evidence shows the code is at fault (same inputs, wrong output), not a
judgement call between two candidates. Write each one so that **another agent, with no other
context, can reproduce it, find the code, write a test and fix it**:
```
#### P<n>. <short title>
- status: open
- step: detection | grouping | matching | RI | best candidate | validation | rules | fit | update | other
- symptom: what the database says (run, compound_idx, compound_name, valid_candidate, is_ref_ri,
  compound_candidate rows: candidate_name, score, ri_diff, score_combined, is_best; peaks; update_run)
- expected: what it should say, and why (the evidence: traces, cos, ΔRI, NNLS)
- reproduce: run(s) + the exact commands of this skill that show it (and their numbers)
- seen in: runs (n), first / last; also in std / tank?
- where the code probably is: `~/gitlabs/esper/src/esper/processing/` (`detection.py`, `identification.py`,
  `rules.py`, `pipeline.py`), `esper/retention_index.py`, `esper/libraries.py`, `esper/fitting.py`,
  `esper/chromatograms.py`, `esper/calibrate.py`, `esper/update.py`; settings in the data directory's esper.yaml
- suggested test: a minimal input → expected output
```
Name a function only if you looked at it; otherwise name the step and the files to look in.
These go into the report (section "Processing problems") and into `processing_issues.md` (step 8).
In the daily pipeline, the next agent (skill esper-fix) takes one `open` hand-off, fixes it on a `claude/`
branch and opens a pull request: the hand-off is all it gets, so the `reproduce` and `suggested test` lines
matter most. Number them `P<n>` (the next free number, never reused).

### 7. Report
Main table, grouped by the four categories above (one sub-table or a `category` column):
**cmp first** (the `compound_idx` in the database, plus merged pieces in brackets; for HIDDEN
compounds, the cmp of the peak they sit under), then rt, esper's name, what it really is,
identity confidence (high / medium / low), evidence (ΔRI to the target, cos, NNLS residual, marker ions),
**context** (step 4: air: episode with factor and runs / always there / also in std / trend;
tank: seen before in … / never seen), target used. **Sort each table by cmp** (ascending).
Use the same cmp-first, cmp-sorted format in the reply to the user and in the saved report.
For air, add a short "Episodes" paragraph if several findings rise in the same runs.
Then separate short lists (also sorted by cmp):
"right name but flagged invalid", "not real (noise / fragments)", "not resolvable".
Then "Library / sheet issues" (missing spectra, wrong sheet rts) and **"Processing problems"**
(step 6 hand-offs, or "none found"). Keep scratch outputs in the scratchpad and give full paths.
Start the report with what changed versus the findings log: new issues, open issues seen again,
open issues no longer present (fixed in esper?).

**Links into esper.** Write every cmp of the saved report as a link that opens esper on it:
`C.link(RUN, cmp=229)` → `[cmp229](esper://open?dir=<data dir>&run=<run>&cmp=229)` (the user
clicks it in VS Code or a browser; esper shows that run and compound). A finding without a cmp of
its own (HIDDEN, missed) links to where it is: `C.link(RUN, target=<sheet name>, rt=<rt>, mass=<marker ion>,
text=<name>)`, or `C.link(RUN, rt=..., mass=..., text=...)` when it is not a target. Make the links with
`C.link` (it adds the data directory and quotes names), never by hand, and only for runs of the esper data
directory (not for the runs before 261110). In a sandbox (`C.use_data_dir`) the links point at the sandbox.

### 8. Update the findings log (always, last step)
- `findings.md`: for each open issue seen again, update `last seen` and `n runs` (and RT/ΔRI if
  it moved); add new issues; move an issue to "Settled" when it has been explained, or note
  "not seen in <run>" when it disappears (remove after ~5 consecutive absences). Add library/sheet
  issues, unexplained real peaks and episodes (air: compounds, first / last run, factor). Edit in place,
  keep it short; no per-run narrative.
  Links (step 7, `C.link`): in the open issues table the `last seen` run is a link to the issue in that run
  (its cmp, else target + rt + marker ion, else rt + marker ion; text = the run name), and each `cmpN`
  written in `esper does` links to that compound of the run it names. Add them to the rows you touch that
  have none yet; leave the runs before 261110 (not in the esper data directory) as plain text.
- `processing_issues.md` (same folder; create it with a `# Processing problems` title if missing): one
  step 6 hand-off per problem, updated in place (`seen in`, new evidence), never duplicated. Mark one
  `fixed?` when it is no longer seen after a software change, and remove it after ~5 runs without it.
  Move a "library/sheet issue" of findings.md here when it turns out to be the software (and the reverse).
  The `status:` line is shared with the skill esper-fix: `open` (new), `pr: claude/<slug> (<date>)` (a fix is
  in a pull request, see `prs.csv`: do not change it, only add `seen in`), `not reproduced (<date>): ...` or
  `needs decision (<date>): ...` (set by esper-fix: re-check the evidence; set it back to `open` with a
  new line of evidence if the problem is real, or move it to findings.md "Settled" if not), `fixed? (<run>)`.
  For each `pr:` hand-off, look up its branch (`headRefName`) in `prs.json`: `MERGED` → `fixed? (merged
  <date>, #<n>)`, then check it is gone from the runs processed since (esper must have been reinstalled
  and the runs reprocessed); `CLOSED` without merge → `needs decision (<date>): #<n> closed without
  merge` plus the reason from its comments / reviews, if any; `OPEN` → leave the status.
- `runs.csv`: append `run,analysed_on,top,n_flagged,n_new_findings,report` (report = path of a
  saved copy, if any). Save the final report to `~/.local/share/esper/nontarget/reports/<run>.md` (Write tool).
- General lessons about the *method* (a new pitfall, a script bug) go into this SKILL.md
  "Known pitfalls", not into the log. Compound findings go into the log, not the skill.

## Known pitfalls (method)
- Do not compare reference rts to sample rts in seconds: the offset is not constant
  (hydrocarbons +4 s at C3–C5, +11..15 s at C6, +6 s at C8 in Oct 2026). Use ΔRI.
  `C.fit_rt(c, targets)` (local offset in seconds) is only a fallback when RI references are missing.
- Other substances.xlsx columns (`E-200 …`, `GSN-004 …`, `KBZ-006`; not imported into esper) are recent measured
  rts in seconds: useful as a second opinion, but convert them to RI with the references of that same run.
- Compound-specific findings (missed compounds, ΔRI values, settled questions) live in the
  findings log, not here.
- PFC names on hydrocarbon spectra that only share m/z 69 are common. Need 119/131/219 for a PFC.
- Isomers / homologues with near-identical spectra (HFO-1234yf vs ze(E), C4F10/C5F12/C6F14):
  decide by RI, not by cos.
- Fragment ratios drift with instrument state (e.g. HCFC-141b 80/81): never claim a co-eluter
  from extra ions without step 3.
- esper's candidates come only from `nist_ei` + `mygu`, restricted to targets with a reference rt and their
  aliases (`processing: suspect: libraries` / `targets_only` of esper.yaml). A target with a spectrum and a
  reference rt that never appears as a candidate in any compound of the run is a step 6 problem (name / alias
  not resolved, file not read).
- Outside the first / last RI reference (before Kr, after o-xylene) the RI is extrapolated: ΔRI is less
  reliable there (decane, alpha-methylstyrene, C9H12-b, Ar/N2/O2).
- The chromatograms are baseline-removed by esper: under the tail of a very large peak the baseline can be
  slightly over- or under-subtracted, so small negative values and offsets near big peaks are not signal.
- `history.py`: the RI of other runs comes from their own references; a run with a wrong reference near the RT
  shows the compound at the wrong rt (`rt` far from `rt_expected`, low cos): check those runs before
  calling the compound absent. Runs that esper update found bad (e.g. filament off, 261102–261103) are not in
  the data directory at all; runs with < 2 references are skipped and listed.
- In `ratio_trend.py` output, also check each ratio against `h_ref`. A real fragment keeps the
  ratio constant whatever the amount. A ratio that falls roughly as 1/h_ref is an independent compound
  (or background), even when air, std and tank share the quarterly medians.
- Tails of very large peaks (toluene, CFC-12, n-butane, acetone, …) hide small co-eluters and
  their marker ions: the spectrum of the detected peaks then shows "missing" ions that are really there.
  Before rejecting a candidate for a missing marker ion within ~10 s after a big peak, run
  `python $S/strip_major.py RUN RT_APEX PROFILE_MZ` (e.g. toluene 2199 92). It subtracts the big peak's own
  profile, so ions of the big compound itself are only reliable down to ~1 % of its height; other ions
  keep the normal detection limit. (Example: chlorobenzene's m/z 77 only appeared after stripping toluene.)
- myriam_ei reference spectra were recorded on real samples and can contain a co-eluter (e.g. HFO-1234zeE.txt holds
  chloroethene's m/z 61.991). Before trusting an NNLS amount, check the reference's exact masses for foreign ions:
  a contaminated reference absorbs the co-eluter and underestimates it.
- When one ion's ratio to its partner differs between air and std at the same date (formaldehyde 30/29: 1.5 vs 0.8),
  the excess is a separate compound even if both ions share one apex.
- `strip_major.py` leaves the big compound's own minor ions (incl. doubly charged, e.g. toluene 45/46/61/62) as a
  "group" at its apex. Before calling it a co-eluter, check its ratio to another ion of the big compound across air and std.
- Polar compounds (esters, ketones) can be overloaded and broad: the apex moves with the amount (ethyl acetate RI 841–868).
  A large ΔRI on a perfect spectrum is then not a mislabel; check apex vs amount over several runs.
- In pandas `iterrows`, `row.name`, `row.first`, `row.flags`, `row.dt` are attributes/methods,
  not columns: use `row["..."]`.
- Compounds made by the fit (`compound.source = 'fit'`, the highest compound_idx) have only `fit` peaks: `C.cmp_spec`
  (extraction peaks only) gives them an empty spectrum, so triage shows `ms:` empty and `unnamed`. Look at their peaks
  directly (`C.load_run` → `p[p.compound_idx == i]`). For a `fit` piece, `peak.height` is the height of the whole fitted
  signal at its apex, not of the piece: use `fit_height` for its own size (2-MP m/z 43: height 88k, fit_height 19k).
  Many of them are the tail of a large peak of the same mass (< 1 s away), not a compound.
- With suspect screening, esper identifies before the fit and does not identify again after it: names and `valid` can
  describe peaks the fit has moved away (a valid compound with `n_peaks` 0). Check `n_peaks` before trusting a name.
- nist_CH / nist_CHON names are the file names, with or without a space after the comma (`Pentane,2,3-dimethyl-`,
  `Hexane, 2,4-dimethyl-`); common names like 2,3-dimethylpentane are not keys. Find the key with
  `[k for k in C.load_spectra() if "imethylpentane" in k]`.
- triage.py's `nospec` only looks up the target name; `sheet_status.py` also follows aliases and the chemical name
  (1-chloropropane_s → `n-propylchloride`, nist). Check a "nospec" target with `sheet_status.py` before calling it unnameable.
- `history.py` silently skips runs with < 2 RI references. Empty runs (no sample: only N2/O2/Ar, ~60 peaks; 261129.1113–.1543) appear only in
  that skip list. Look at it, and at the run after such a gap: it can hold stray peaks (an early Xe peak taken as Xe-A in 261129.1713).
- One-ion compounds can be *valid*: a lone m/z 43 on a noise plateau scores 0.96 against acetone / ethyl acetate / butanone.
  Look at the trace before accepting a valid few-ions name.

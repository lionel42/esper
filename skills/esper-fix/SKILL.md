---
name: esper-fix
description: Fix one suspected bug of the esper processing software reported by the skill esper-nontarget (a hand-off of processing_issues.md) in a separate git clone of esper - reproduce it with a failing test, fix it, show the effect on the affected runs by reprocessing them in a sandbox (never the real data), and write the pull request text that explains the problem and the fix. Also answers the review of such a fix. Used by the unattended daily pipeline (scripts/run_claude_daily.sh), which does the commits, push and pull request itself.
---

# Fix a processing problem of esper

You get, in the prompt: the **clone** `CLONE` (a git checkout of esper on a fresh `claude/` branch
of `origin/main`: edit the code there), the **base** clone `BASE` (`origin/main`, untouched: the code
"before"), the **output folder** `OUT` (your cwd: scratch files, sandboxes and the files below), the
findings-log folder `STATE` (with `processing_issues.md`), the python of esper, and the **mode**:
`new` (pick a hand-off and fix it) or `review` (answer a review of the fix already on the branch).
Your cwd is not the clone: give it explicitly (`<python> -m pytest CLONE/tests`, `ruff check CLONE`,
`git -C CLONE diff`). The pipeline sets `PYTHONPATH` to `CLONE/src` (and the esper-nontarget
scripts): python and pytest import the clone's esper, not the installed one.

You do **not** commit, push or open the pull request: the pipeline does it from the files you
write in `OUT`. You cannot run `git commit`, `git push` or `gh`. Never edit the user's own
checkout (`~/gitlabs/esper`) nor the real data directory: only the clone, `OUT` and
`STATE/processing_issues.md`.

## Mode `new`

### 1. Pick one hand-off
Read `STATE/processing_issues.md` and `STATE/prs.csv` (the pull requests already opened:
`date,handoff,branch,pr,verdict`). Take **one** hand-off whose `status` is `open` (or has no
status) and that has no open pull request (its branch in `prs.csv`, state `OPEN` in `prs.json`, the
pull requests on GitHub given in the prompt). A hand-off whose pull request was closed without
merge is not `open` (the analysis marks it `needs decision`): do not take it again unless its status
was set back to `open` with new evidence, and then read the comments of the closed one first.
Prefer, in order: the most runs in
`seen in`, a concrete `suggested test`, a small fix. Skip hand-offs whose cause is outside esper
(peaxart, twutils, masscal, the libraries or substances.xlsx): those are not yours.
If nothing is left: write `OUT/skip.md` ("no open hand-off") and stop.

### 2. Understand and reproduce it
- Read the code it names in the clone (`CLONE/src/esper/...`), and the tests next to it (`CLONE/tests/`).
- Reproduce on the real database, read-only, with the `reproduce` commands of the hand-off
  (the esper-nontarget scripts; `import common as C`).
- Make a **"before" sandbox** of the affected runs (at most 3; the ones of `seen in`) with the base code:
  ```
  <python> ~/.claude/skills/esper-fix/scripts/sandbox.py run OUT/before RUN [RUN ...] --src BASE
  ```
  (~1 min per run). It copies the database and the chromatograms of these runs, so the real data
  is never written. Check that the symptom is there too (`C.use_data_dir("OUT/before")`).
- If the symptom is not there (already fixed on main, or the hand-off is wrong), do not fix
  anything: write `OUT/skip.md` with what you ran and saw, set the hand-off's `status:` to
  `not reproduced (<date>): <one line>`, and stop.

### 3. A test that fails, then the fix
- Write the **smallest test** that shows the bug (`CLONE/tests/test_<module>.py`, synthetic data like
  the tests next to it: no access to the real data directory) and check that it **fails** before you fix:
  `<python> -m pytest CLONE/tests/test_x.py -q -k name`. (The reviewer runs it against main with
  `sandbox.py test CLONE/tests/test_x.py --src BASE`: it must fail there.)
- Fix the code, in the style of the module (read its docstring and neighbours first). Keep the fix
  to the bug: no refactoring, no unrelated cleanups.
- If the fix changes the results of a processing part, bump its version (`DETECTION_VERSION`,
  `IDENTIFICATION_VERSION`, `FIT_VERSION`, ...; see `src/esper/provenance.py`) so that the processed
  runs become outdated. Say in the PR which one and why.
- Run the whole suite and ruff (the CI runs both):
  ```
  <python> -m pytest CLONE/tests -q
  /shared/pyenv/bin/ruff check CLONE
  /shared/pyenv/bin/ruff format --check CLONE   # `ruff format <files>` on the files you changed if it fails
  ```
  Everything must pass. A test failing on main too is not yours: say so in the PR.

### 4. Show the effect
```
<python> ~/.claude/skills/esper-fix/scripts/sandbox.py run OUT/after RUN [RUN ...] --src CLONE
<python> ~/.claude/skills/esper-fix/scripts/sandbox.py compare OUT/before OUT/after RUN [RUN ...]
```
Also run one **std** run and one other air run of another day, not in the hand-off, the same way
(before and after): what changes there must be explained by the fix too. Re-run the hand-off's
`reproduce` command on `OUT/after`: the symptom must be gone.

### 5. Write the pull request
In `OUT`:
- `handoff.txt`: the hand-off id and title (e.g. `P1. Suspect screening: the fit moves peaks ...`).
- `branch.txt`: a short slug, lowercase, `a-z0-9-`, e.g. `fit-reidentify-moved-peaks` (the pipeline
  makes it `claude/<slug>`).
- `commit_msg.txt`: a one-line summary (≤ 72 characters), a blank line, then 2–5 lines of why.
- `pr_title.txt`: one line.
- `pr_body.md`, for someone who knows esper but not this run:
  ```
  ## Problem
  What esper did wrong, on which runs, with the numbers (compound_idx, names, scores, peaks).
  How it was found (skill esper-nontarget, hand-off <id>).
  ## Cause
  Where in the code and why (file:function).
  ## Fix
  What changed. Version bumped (or why none).
  ## Effect on the data
  The output of `sandbox.py compare` for the hand-off runs and the control runs (std + other air),
  trimmed to the relevant rows, with one sentence per change: expected or not.
  ## Tests
  The new test (fails before / passes after), the suite and ruff.
  ## Not done / open questions
  ```
Then set the hand-off's `status:` in `processing_issues.md` to `pr: claude/<slug> (<date>)` (one line,
the rest of the hand-off untouched).

## Mode `review`

The prompt gives the review (`OUT/review.md`) of the fix already committed on the branch checked out in `CLONE`,
and the folder of the first round (its sandboxes `before` can be reused).
Address every point that is right, explain in one line each the ones you do not follow. Run the
tests and ruff again, and redo the sandbox `after` + `compare` if the code changed. Write
`OUT/commit_msg.txt` (what this round changed) and `OUT/reply.md` (one bullet per review point:
done / not done and why; then the new `compare` output if it changed). Do not touch
`pr_body.md` unless the problem, cause or effect described there changed.

## Limits
- One hand-off per run. If the fix turns out to need a design decision (two reasonable behaviours,
  a schema change, a change of the esper.yaml settings), do not choose: write `OUT/skip.md` with
  the options and set the hand-off's `status:` to `needs decision (<date>): <one line>`.
- Never edit the hand-off's evidence; add a line `- fix notes:` if you learned something useful.

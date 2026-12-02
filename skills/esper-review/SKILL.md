---
name: esper-review
description: Review a fix of the esper processing software made by the skill esper-fix (a claude/ branch with its pull request text) - check that the test really shows the bug, that the code is right and minimal, and above all what the fix does to the data, by reprocessing the affected runs and control runs in a sandbox. Writes a verdict (approve / changes) and the review comment. Used by the unattended daily pipeline (scripts/run_claude_daily.sh).
---

# Review a fix of esper

You get, in the prompt: the **clone** `CLONE` with the fix branch checked out, the **base** clone
`BASE` (`origin/main`), the pull request text (`pr_body.md`), the **output folder** `OUT` (your cwd),
the review round, and the python of esper. You did not write this fix: judge it from the code and
the data, not from the explanation. You may not edit the clone (anything left there is discarded);
write only in `OUT`. Your cwd is not the clone: give it explicitly (`git -C CLONE ...`,
`<python> -m pytest CLONE/tests`). `PYTHONPATH` is the clone's `src`: python imports the fixed esper.

## Checks

1. **The diff.** `git -C CLONE diff origin/main...HEAD` (and `git -C CLONE log origin/main..HEAD`). Read the changed
   functions in full, and their callers. Is the change minimal and in the style of the module?
   Anything unrelated?
2. **Correctness.** Does it fix the cause, or only hide the symptom of this run? Other inputs
   it breaks: other methods (target vs suspect), runs without RI references, the GUI edits
   (`compound_identification`, fit overrides), empty / single-peak compounds, older databases.
3. **The test.** It must pass on the branch and **fail on the old code**:
   ```
   <python> -m pytest CLONE/tests/test_x.py -q -k name                                    # the branch
   <python> ~/.claude/skills/esper-fix/scripts/sandbox.py test CLONE/tests/test_x.py --src BASE -k name   # main: must fail
   ```
   A test that passes on main does not show the bug: changes requested. Read it: does it assert
   the behaviour, or only that nothing crashes?
   Then the whole suite and ruff: `<python> -m pytest CLONE/tests -q`, `/shared/pyenv/bin/ruff check CLONE`,
   `/shared/pyenv/bin/ruff format --check CLONE`.
4. **Versions.** If the results of a processing part change, its `*_VERSION` must be bumped
   (`CLONE/src/esper/provenance.py` explains them); if it is bumped, the results must change.
5. **The data (the most important).** Reprocess, in sandboxes (never the real data), the runs
   of the pull request **and** controls the author did not pick: one std run and one air run
   from another week (newest from `C.runs()`; `import common as C`).
   ```
   <python> ~/.claude/skills/esper-fix/scripts/sandbox.py run OUT/before RUN ... --src BASE
   <python> ~/.claude/skills/esper-fix/scripts/sandbox.py run OUT/after  RUN ... --src CLONE
   <python> ~/.claude/skills/esper-fix/scripts/sandbox.py compare OUT/before OUT/after RUN ...
   ```
   Every change must be explained by the fix. A valid compound that disappears, an RI reference
   lost, many new unnamed compounds: changes requested unless the pull request explains them.
   Check that the numbers in the pull request match yours.

## Output

`OUT/review.md`, first line exactly `VERDICT: approve` or `VERDICT: changes`, then:
```
## Review (round N)
<2-3 sentences: what the fix does and your judgement>
### Must change
- file:line - what and why (only real problems: wrong results, missing test, broken case)
### Should consider
- ...
### Data check
runs reprocessed, the compare summary, anything unexplained
```
Approve when nothing is in "Must change". Do not ask for style changes ruff does not ask for, nor
for refactoring. Be concrete: the author gets only this file.

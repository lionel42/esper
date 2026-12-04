---
name: esper-report
description: Write the short HTML page that tells the user what the daily esper agents did - which run was analysed and what was found (skill esper-nontarget), which processing problem was fixed and the pull request opened (esper-fix), what the review said (esper-review), which pull requests wait for them, and what went wrong in the pipeline itself. Used as the last stage of the unattended daily pipeline (scripts/run_claude_daily.sh).
---

# Daily report of the esper agents

The reader is the user: they know esper and the data, they were not there. They open the page
once a day and want to know in one minute **what happened, what changed in the data, and what
they have to do**. You only read and summarise; you never change anything else.

## Inputs (paths in the prompt)
- `stages.tsv`: each stage of today's pipeline (`stage, exit status, seconds, log`): analyse,
  fix, review rounds, push / pull request. A stage that is missing did not run (the line says why).
- the stage logs (`claude -p` output; read the end of each, and the whole one of a failed stage).
- the analysis report of the run (`STATE/reports/<run>.md`) and the line of `STATE/runs.csv`.
- `STATE/processing_issues.md` (hand-offs and their `status:`), `STATE/prs.csv` (the pull requests
  of the pipeline: `date,handoff,branch,pr,verdict`).
- the fix and review folders (`pr_body.md`, `review_*.md`, `reply_*.md`, `skip.md`).
- `prs.json`: the open and recent pull requests of the repository (`gh pr list`, with comments,
  latest reviews and CI checks in `statusCheckRollup`); the pipeline's are those whose `headRefName`
  starts with `claude/`. If it is `[]` and `stages.tsv` has a failed `prs-fetch`, say so under
  "Pipeline health" (gh not logged in?) instead of reporting no pull requests.

## The page
Write one self-contained HTML file (inline CSS, no script, no external font or link other than
the pull requests, the `file://` report and the `esper://` links below) to the path given in the prompt. Light and dark (`prefers-color-scheme`),
readable on a phone, system font, max width ~860 px.

Order:
1. **Title + one status line**: date, and one of: ✅ all stages ran / ⚠️ <stage> failed / ⏭ nothing to do.
2. **What you need to do** (first, even if empty: "nothing"): pull requests to look at (approved
   ones first: link, title, one line of what it changes in the data), decisions asked by the agents
   (`needs decision` hand-offs, `skip.md`), pipeline failures to fix.
3. **Run analysed**: run name, type, n flagged / n new findings; the 3–6 most important findings
   (category, cmp, name, what it really is, context: episode / always there / new), and what
   changed versus the findings log (new / seen again / gone). Link the full markdown report
   (`file://` path).
4. **Fix of today**: the hand-off, the pull request (link), the cause in one sentence, the effect on
   the data (the `compare` summary: what changed in which runs), the review verdict per round and
   its main points. Or why there was none (`skip.md`).
5. **Pull requests of the agents**: a table of all `claude/` pull requests: number (link), title,
   state (draft / ready / merged / closed), review verdict, CI (pass / fail / pending, from
   `statusCheckRollup`), age in days. Flag those open > 7 days and those whose CI fails.
6. **Pipeline health**: one line per stage (status, duration); for a failure, the error lines from the log
   and what it means. Mention runs that esper update marked failed if the analysis report lists them.

**Links into esper.** Each `cmpN` (and each finding without a cmp) of the run analysed is a link
that opens esper on it: copy the `esper://open?...` URL of that finding from the analysis report (it
writes them with `C.link`), as `<a href="esper://open?...">cmp229</a>` (`&` written `&amp;` in the
attribute). Never make one up: a finding the report gives no link for stays plain text.

Write plainly: short sentences, numbers with units, compound names as in esper, `cmpN` for compounds.
No praise, no filler, nothing you did not read in the inputs. If an input is missing, say so on the
page instead of guessing.

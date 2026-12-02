#!/bin/bash
# Daily pipeline of Claude agents on esper (unattended, one `claude -p` per stage):
#   1. analyse  skill esper-nontarget: the newest not-yet-analysed air run -> report, findings log,
#               hand-offs of suspected software bugs (processing_issues.md)
#   2. fix      skill esper-fix: one open hand-off, fixed with a test on a claude/<slug> branch of a
#               separate clone of esper; this script commits, pushes the branch, opens a draft PR
#      review   skill esper-review (fresh agent): verdict + PR comment; "changes" -> esper-fix answers
#               it, up to MAX_ROUNDS rounds; "approve" -> the PR is marked ready for review
#   3. report   skill esper-report: HTML page $STATE/html/<stamp>.html (and latest.html)
# Only claude/* branches are ever pushed (checked here and by a pre-push hook of the clone);
# nothing is merged. The agents never write to the real data: fixes are tried in sandboxes.
#
# Needs: claude; gh logged in with push rights on $GH_REPO (gh auth login && gh auth setup-git).
# Crontab example:  30 7 * * * /path/to/esper/scripts/run_claude_daily.sh
# Some stages only:  STAGES="analyse report" scripts/run_claude_daily.sh
# Override paths with environment variables if they differ on this machine.
set -euo pipefail
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
SKILLS="analyse:esper-nontarget fix:esper-fix review:esper-review report:esper-report"
export ESPER_DATA_DIR="${ESPER_DATA_DIR:-/media/Shuttle/TOF-Data/esper}"
PYTHON="${PYTHON:-/home/coli/envs/tof-refactor/bin/python}"
RUFF="${RUFF:-/shared/pyenv/bin/ruff}"
export SHARED="${SHARED:-/shared}"
export ESPER_NONTARGET_DIR="${ESPER_NONTARGET_DIR:-$HOME/.local/share/esper/nontarget}"
GH_REPO="${GH_REPO:-lionel42/esper}"
STAGES="${STAGES:-analyse fix report}"
MAX_ROUNDS="${MAX_ROUNDS:-2}"            # review rounds of a fix
STAGE_TIMEOUT="${STAGE_TIMEOUT:-3h}"     # of each claude call
STATE="$ESPER_NONTARGET_DIR"
LOGDIR="$STATE/cron_logs"
STAMP="$(date +%Y%m%d_%H%M)"
WORK="$STATE/work/$STAMP"
AGENT_DIR="$STATE/agent"
CLONE="$AGENT_DIR/esper"                 # fix branches (claude/*)
BASE="$AGENT_DIR/esper-main"             # origin/main: the code "before"
KEEP_DAYS=60
ANALYSE_SCRIPTS="$REPO/skills/esper-nontarget/scripts"
CO_AUTHOR="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
PR_FOOTER="🤖 Generated with [Claude Code](https://claude.com/claude-code)"

command -v claude >/dev/null || { echo "claude not found in PATH (install: curl -fsSL https://claude.ai/install.sh | bash)" >&2; exit 1; }

# Install the skills on this machine (symlinks to the repo copies); replaces a stale or dangling
# link, but never a real directory someone put there
mkdir -p "$HOME/.claude/skills"
for entry in $SKILLS; do
  src="$REPO/skills/${entry#*:}" link="$HOME/.claude/skills/${entry#*:}"
  if [ -L "$link" ] || [ ! -e "$link" ]; then
    ln -sfn "$src" "$link"
  elif [ "$(readlink -f "$link")" != "$src" ]; then
    echo "warning: $link is not a link to $src, using it as is" >&2
  fi
done

# Findings log, created empty on a new machine
mkdir -p "$LOGDIR" "$STATE/reports" "$STATE/html" "$WORK"
[ -f "$STATE/runs.csv" ] || echo "run,analysed_on,top,n_flagged,n_new_findings,report" > "$STATE/runs.csv"
[ -f "$STATE/findings.md" ] || printf '# esper-nontarget: findings log\n\n## Open issues\n\n## Library / sheet issues\n\n## Settled\n\n## Unexplained\n' > "$STATE/findings.md"
[ -f "$STATE/processing_issues.md" ] || printf '# Processing problems\n\nSuspected bugs of the processing software, one hand-off each (skill esper-nontarget, step 6).\n' > "$STATE/processing_issues.md"
[ -f "$STATE/prs.csv" ] || echo "date,handoff,branch,pr,verdict" > "$STATE/prs.csv"

# One pipeline at a time; record skipped days instead of exiting silently
exec 9>"$STATE/.lock"
flock -n 9 || { echo "$(date '+%F %T') previous run still active, skipped" | tee -a "$LOGDIR/skipped.log"; exit 0; }

# Drop old logs, work directories and pages
find "$LOGDIR" -name '*.log' ! -name skipped.log -mtime +"$KEEP_DAYS" -delete
find "$STATE/work" -mindepth 1 -maxdepth 1 -type d -mtime +"$KEEP_DAYS" -exec rm -rf {} +
find "$STATE/html" -name '2*.html' -mtime +"$KEEP_DAYS" -delete

# ---------------------------------------------------------------------------------------- helpers
STAGES_TSV="$WORK/stages.tsv"
printf 'stage\tstatus\tseconds\tlog\n' > "$STAGES_TSV"
say() { printf '%s  %s\n' "$(date +%T)" "$*"; }
# record STAGE STATUS [SECONDS] [LOG]: one line of stages.tsv, also printed
record() {
  printf '%s\t%s\t%s\t%s\n' "$1" "$2" "${3:-0}" "${4:-}" >> "$STAGES_TSV"
  local s="$2" d="${3:-0}"
  case "$s" in
    0) s="ok" ;;
    124) s="timed out after $STAGE_TIMEOUT" ;;
    [0-9]*) s="failed (exit $s)" ;;
  esac
  [ "$d" -gt 0 ] && s="$s, $((d / 60)) min $((d % 60)) s"
  say "$1: $s${4:+  (log $4)}"
}
wants() { [[ " $STAGES " == *" $1 "* ]]; }

# Pull requests of the repository (state, comments, reviews, CI checks) -> $1; [] if gh fails
PR_FIELDS="number,title,url,state,isDraft,headRefName,createdAt,updatedAt,mergedAt,closedAt,reviewDecision,latestReviews,comments,statusCheckRollup"
fetch_prs() {
  gh pr list --repo "$GH_REPO" --state all --limit 50 --json "$PR_FIELDS" > "$1" 2> "$1.err" \
    || { echo "[]" > "$1"; record "prs-fetch" "failed: gh pr list" 0 "$1.err"; }
}

# run_claude NAME CWD MAX_TURNS PROMPT ALLOWED... : one agent; records its status, returns it
run_claude() {
  local name="$1" cwd="$2" turns="$3" prompt="$4"; shift 4
  local log="$LOGDIR/$STAMP.$name.log" start=$SECONDS status=0
  say "$name: started (claude, log $log)"
  ( cd "$cwd" && timeout --kill-after=60 "$STAGE_TIMEOUT" claude -p "$prompt" \
      --allowedTools "$@" \
      --add-dir "$ESPER_DATA_DIR" "$SHARED" "$STATE" "$REPO/skills" "$AGENT_DIR" \
      --max-turns "$turns" ${CLAUDE_MODEL:+--model "$CLAUDE_MODEL"} ) > "$log" 2>&1 || status=$?
  record "$name" "$status" $((SECONDS - start)) "$log"
  return "$status"
}

READ_ONLY=("Read" "Glob" "Grep" "Skill"
  "Bash(ls:*)" "Bash(head:*)" "Bash(tail:*)" "Bash(grep:*)" "Bash(wc:*)" "Bash(date:*)")
GIT_READ=("Bash(git -C $CLONE diff:*)" "Bash(git -C $CLONE log:*)" "Bash(git -C $CLONE show:*)"
  "Bash(git -C $CLONE status:*)" "Bash(git -C $BASE log:*)" "Bash(git -C $BASE show:*)")

# Commit what the fix agent changed (code, tests, docs only: never stray outputs), with its message
commit_fix() {
  local out; out="$(readlink -f "$1")"
  [ -s "$out/commit_msg.txt" ] || { echo "no commit_msg.txt in $out" >&2; return 1; }
  git -C "$CLONE" add -A -- src tests docs README.md pyproject.toml 2>/dev/null || true
  git -C "$CLONE" diff --cached --quiet && { echo "the fix changed no file" >&2; return 1; }
  local stray; stray="$(git -C "$CLONE" status --porcelain --untracked-files=all | grep -v '^[MADR] ' || true)"
  [ -z "$stray" ] || printf 'not committed (outside src/tests/docs):\n%s\n' "$stray" >&2
  { cat "$out/commit_msg.txt"; printf '\n\n%s\n' "$CO_AUTHOR"; } > "$out/.commit_msg"
  git -C "$CLONE" commit -q -F "$out/.commit_msg"
}

# Push the current branch of the clone: only claude/*, never main / master
push_branch() {
  local branch; branch="$(git -C "$CLONE" symbolic-ref --short HEAD)"
  case "$branch" in
    claude/*) ;;
    *) echo "refusing to push $branch: only claude/* branches" >&2; return 1 ;;
  esac
  git -C "$CLONE" push -q -u origin "HEAD:refs/heads/$branch"
}

prepare_clones() {
  mkdir -p "$AGENT_DIR"
  local d
  for d in "$CLONE" "$BASE"; do
    [ -d "$d/.git" ] || git clone -q "https://github.com/$GH_REPO.git" "$d"
    git -C "$d" fetch -q --prune origin
    git -C "$d" reset -q --hard
    git -C "$d" clean -qfdx
  done
  git -C "$BASE" checkout -q --detach origin/main
  # second guard: the clone refuses to push anything but claude/* branches
  cat > "$CLONE/.git/hooks/pre-push" <<'HOOK'
#!/bin/sh
# esper agents (scripts/run_claude_daily.sh): only claude/* branches may be pushed
while read -r local_ref local_sha remote_ref remote_sha; do
  case "$remote_ref" in
    refs/heads/claude/*) ;;
    *) echo "pre-push: refusing to push $remote_ref (only claude/* branches)" >&2; exit 1 ;;
  esac
done
HOOK
  chmod +x "$CLONE/.git/hooks/pre-push"
  git -C "$CLONE" checkout -q -B "claude/wip-$STAMP" origin/main
}

PATHS="Paths on this machine: findings log, runs.csv, processing_issues.md, prs.csv and reports in $STATE; \
esper data directory (database path in its esper.yaml, chromatograms) in $ESPER_DATA_DIR (read only: never write there); \
substances.xlsx and peaksdb in $SHARED/data; python: $PYTHON; ruff: $RUFF; \
pull requests of $GH_REPO (gh pr list at the start of today's pipeline: state, comments, reviews, CI checks): $WORK/prs.json."
fetch_prs "$WORK/prs.json"

# ---------------------------------------------------------------------------------------- 1. analyse
say "esper daily pipeline $STAMP: stages '$STAGES', work folder $WORK"
n_runs_before=$(wc -l < "$STATE/runs.csv")
n_prs_before=$(wc -l < "$STATE/prs.csv")

if wants analyse; then
  mkdir -p "$WORK/analyse"
  ( export PYTHONPATH="$ANALYSE_SCRIPTS"   # ad-hoc `python -c "import common"` from the work dir
    run_claude analyse "$WORK/analyse" 150 \
      "Use the esper-nontarget skill on the newest not-yet-analysed air run. Follow every step including updating the findings log and saving the report. $PATHS" \
      "Bash($PYTHON:*)" "${READ_ONLY[@]}" \
      "Edit(/$STATE/**)" "Write(/$STATE/**)" \
      "Edit(/$REPO/skills/esper-nontarget/SKILL.md)" ) || true
else
  record analyse "not run (STAGES)"
fi

# ---------------------------------------------------------------------------------------- 2. fix + review
fix_and_review() {
  if ! gh auth status -h github.com >/dev/null 2>&1; then
    record fix "not run: gh is not logged in (gh auth login && gh auth setup-git)"
    return 0
  fi
  local start=$SECONDS
  say "fix: preparing the clones in $AGENT_DIR"
  prepare_clones > "$LOGDIR/$STAMP.git.log" 2>&1 || { record git-setup "failed" $((SECONDS - start)) "$LOGDIR/$STAMP.git.log"; return 0; }

  export PYTHONPATH="$CLONE/src:$ANALYSE_SCRIPTS"   # python, pytest: the clone's esper
  local out="$WORK/fix"; mkdir -p "$out"
  local fix_allowed=("Bash($PYTHON:*)" "Bash($RUFF:*)" "${READ_ONLY[@]}" "${GIT_READ[@]}"
    "Edit(/$CLONE/**)" "Write(/$CLONE/**)" "Edit(/$WORK/**)" "Write(/$WORK/**)"
    "Edit(/$STATE/processing_issues.md)")
  local where="Clone (edit here, it is on the branch claude/wip-$STAMP): $CLONE. Base clone (origin/main, do not edit): $BASE. Output folder OUT: $out (your cwd: write scratch files and sandboxes here). Use git as \`git -C $CLONE ...\` (diff, log, show, status only)."

  run_claude fix "$out" 200 \
    "Use the esper-fix skill in mode new. $where $PATHS" "${fix_allowed[@]}" || true

  if [ -f "$out/skip.md" ]; then
    record fix-result "no fix: $(head -c 200 "$out/skip.md" | tr '\n\t' '  ')"
    return 0
  fi
  local slug; slug="$(head -1 "$out/branch.txt" 2>/dev/null | tr 'A-Z_ ' 'a-z--' | tr -cd 'a-z0-9-' | cut -c1-50)"
  [ -n "$slug" ] && [ -s "$out/pr_title.txt" ] && [ -s "$out/pr_body.md" ] \
    || { record fix-result "failed: branch.txt / pr_title.txt / pr_body.md missing"; return 0; }
  local branch="claude/$slug"
  git -C "$CLONE" ls-remote --exit-code --heads origin "$branch" >/dev/null 2>&1 && branch="$branch-$STAMP"
  local plog="$LOGDIR/$STAMP.pr.log" url
  {
    git -C "$CLONE" branch -M "$branch" &&
    commit_fix "$out" &&
    push_branch &&
    { cat "$out/pr_body.md"; printf '\n\n---\nFound and fixed by the daily esper agents (`scripts/run_claude_daily.sh`): hand-off %s of `processing_issues.md`, run %s.\n\n%s\n' \
        "$(head -1 "$out/handoff.txt" 2>/dev/null | cut -c1-120)" "$STAMP" "$PR_FOOTER"; } > "$out/.pr_body" &&
    url="$(gh pr create --repo "$GH_REPO" --draft --base main --head "$branch" \
            --title "$(head -1 "$out/pr_title.txt")" --body-file "$out/.pr_body")"
  } > "$plog" 2>&1 || { record pull-request "failed" 0 "$plog"; return 0; }
  echo "$url" >> "$plog"
  record pull-request "0" 0 "$plog"
  say "pull request: $url"
  local handoff; handoff="$(head -1 "$out/handoff.txt" 2>/dev/null | tr -d '",' | cut -c1-100)"
  printf '%s,"%s",%s,%s,%s\n' "$(date +%F)" "$handoff" "$branch" "$url" "pending" >> "$STATE/prs.csv"

  local round verdict="none" review_allowed=("Bash($PYTHON:*)" "Bash($RUFF:*)" "${READ_ONLY[@]}" "${GIT_READ[@]}")
  for round in $(seq 1 "$MAX_ROUNDS"); do
    local rout="$WORK/review$round"; mkdir -p "$rout"
    cp "$out/pr_body.md" "$rout/pr_body.md"
    run_claude "review$round" "$rout" 150 \
      "Use the esper-review skill, round $round, on the pull request $url (branch $branch). Clone with the branch checked out (do not edit): $CLONE. Base clone (origin/main): $BASE. Pull request text: $rout/pr_body.md. Output folder OUT: $rout (your cwd; write review.md and sandboxes here). Use git as \`git -C $CLONE ...\` (diff origin/main...HEAD, log, show, status only). $PATHS" \
      "${review_allowed[@]}" "Edit(/$rout/**)" "Write(/$rout/**)" || true
    # the reviewer may not change the branch: drop anything it left
    git -C "$CLONE" reset -q --hard && git -C "$CLONE" clean -qfd
    [ -s "$rout/review.md" ] || { record "review$round-result" "failed: no review.md"; break; }
    verdict="$(head -1 "$rout/review.md" | sed -n 's/^VERDICT: *\(approve\|changes\).*/\1/p')"
    { printf '**Automated review, round %s** (skill esper-review)\n\n' "$round"; tail -n +2 "$rout/review.md"; } > "$rout/.comment"
    gh pr comment "$url" --repo "$GH_REPO" --body-file "$rout/.comment" >> "$plog" 2>&1 || true
    record "review$round-result" "${verdict:-unknown}"
    [ "$verdict" = changes ] || break
    [ "$round" -lt "$MAX_ROUNDS" ] || break
    local fout="$WORK/fix_r$round"; mkdir -p "$fout"
    cp "$rout/review.md" "$fout/review.md"
    run_claude "fix_r$round" "$fout" 150 \
      "Use the esper-fix skill in mode review: answer the review $fout/review.md of the fix already committed on the branch $branch (pull request $url). Clone (edit here, the branch is checked out): $CLONE. Base clone (origin/main, do not edit): $BASE. Earlier sandboxes: $out. Output folder OUT: $fout (your cwd). Use git as \`git -C $CLONE ...\` (diff, log, show, status only). $PATHS" \
      "${fix_allowed[@]}" || true
    { commit_fix "$fout" && push_branch; } >> "$plog" 2>&1 \
      || { record "fix_r$round-result" "failed: nothing committed or push failed" 0 "$plog"; break; }
    [ -s "$fout/reply.md" ] && { printf '**Answer to review round %s** (skill esper-fix)\n\n' "$round"; cat "$fout/reply.md"; } > "$fout/.comment" \
      && gh pr comment "$url" --repo "$GH_REPO" --body-file "$fout/.comment" >> "$plog" 2>&1 || true
  done
  if [ "$verdict" = approve ]; then
    gh pr ready "$url" --repo "$GH_REPO" >> "$plog" 2>&1 || true
  fi
  # verdict into prs.csv (the line of this pull request)
  local tmp; tmp="$(mktemp "$STATE/.prs.XXXX")"
  awk -F, -v OFS=, -v u="$url" -v v="${verdict:-unknown}" '$4 == u { $5 = v } { print }' "$STATE/prs.csv" > "$tmp" && mv "$tmp" "$STATE/prs.csv"
}
if wants fix; then
  ( fix_and_review ) || record fix "failed (script error)"
else
  record fix "not run (STAGES)"
fi

# ---------------------------------------------------------------------------------------- 3. report
if wants report; then
  fetch_prs "$WORK/prs.json"   # again: the fix stage may have opened one
  html="$STATE/html/$STAMP.html"
  run_claude report "$WORK" 60 \
    "Use the esper-report skill. Write the page to $html. Today's work folder (stages.tsv, prs.json, fix*/ and review*/ folders): $WORK. Stage logs: listed in stages.tsv. Findings log, runs.csv, reports, processing_issues.md and prs.csv: $STATE." \
    "${READ_ONLY[@]}" "Write(/$STATE/html/**)" || true
  [ -s "$html" ] && ln -sfn "$(basename "$html")" "$STATE/html/latest.html"
fi

# ---------------------------------------------------------------------------------------- summary
say "done"
echo
echo "Results of $STAMP:"
if [ "$(wc -l < "$STATE/runs.csv")" -gt "$n_runs_before" ]; then
  echo "  analysis report:  $(tail -1 "$STATE/runs.csv" | cut -d, -f6)"
else
  echo "  analysis report:  none (no run analysed, see the analyse log)"
fi
if [ "$(wc -l < "$STATE/prs.csv")" -gt "$n_prs_before" ]; then
  echo "  pull request:     $(tail -1 "$STATE/prs.csv" | cut -d, -f4)"
fi
[ -n "${html:-}" ] && [ -s "$html" ] && echo "  summary page:     $html"
echo "  findings log:     $STATE/findings.md"
echo "  hand-offs:        $STATE/processing_issues.md"
echo "  stages:           $STAGES_TSV"
echo "  logs:             $LOGDIR/$STAMP.*.log"
exit 0

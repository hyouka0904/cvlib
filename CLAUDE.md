# CLAUDE.md

@AGENTS.md

## Git Commit Guidelines

### Format
Follow Conventional Commits 1.0.0: `<type>(<scope>): <description>` (scope optional).

Types: feat, fix, docs, style, refactor, perf, test, build, ci, chore, revert.

### Message rules
- Write in English, imperative mood, lowercase type and scope.
- Subject ≤ 72 chars, no trailing period.
- Describe the actual change, not the task request. Avoid vague subjects like "update" or "fix bug".
- Add a body when the motivation or details are not obvious. Separate subject, body, and footer with blank lines.
- Mark breaking changes with `!` and a `BREAKING CHANGE:` footer.
- Never fabricate issue references or test results.

### Workflow
- Check `git status` and `git diff` before staging; review staged changes before committing.
- One logical change per commit; split unrelated changes.
- Never commit unrelated user modifications, secrets, credentials, or temp files.
- Run relevant tests before committing. Never bypass Git hooks.
- Never amend, rebase, or force-push without explicit permission.
- Pushing to a remote is allowed directly on working branches (feature/topic branches). Never push directly to main, master, or other default/protected branches without explicit permission.

## Branch Workflow

- Work on the `claude` branch; commit and push to `origin/claude`.
- When the user asks to merge into main, merge `claude` into `main` locally and push `main` directly. Do not open pull requests.
- After the merge, keep `claude` in step with `main`.

## Handoff Notes

Continuously keep handoff information up to date in `HANDOFF.md`.

Include:
- Task goal
- Completed items
- Unfinished items
- Key decisions
- Test commands and results
- Next steps

Update it after each major milestone is completed, not only at the end of the task.

Keep it short and current. It describes the state now, not the history:
- With every update, also tidy it: correct or remove what no longer holds, instead of only adding a new entry.
- Once work is merged into `main`, shorten it to one line, or drop it when a document already covers it. Commits and `git log` keep the history.
- Before removing an entry, move what stays useful to its place: reasons to `design/decisions.md`, how things work to the feature documents. Keep open items and known pitfalls in `HANDOFF.md`.
- Replace test results with those of the latest run; do not keep a list of old ones.
- Aim for at most about 150 lines. Tidy it before going on when it gets longer.

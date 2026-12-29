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

## Task Handoff

- Read `HANDOFF.md` at the start of each task and update it after significant progress or blockers.
- Maintain a current snapshot covering objectives, progress, unresolved issues, constraints, important decisions, verification status, and next steps.
- Include reproduction steps, errors, and investigation details for unresolved failures.
- Replace outdated information. Do not accumulate historical logs or session entries.
- Once work is merged into `main`, shorten it to one line, or drop it when a document already covers it.
- Aim for at most about 150 lines. Tidy it before going on when it gets longer.
- Document features and implementation details in the appropriate project documentation.
- Ensure another session can continue without reading previous conversations.
- Ask before removing information whose relevance is unclear.
- Finalize and commit `HANDOFF.md` alongside related changes.
- Do not modify it after committing merely to record Git results. Report those in chat.
- Check `git status` before finishing and preserve unrelated user changes.

## Agent skills

### Issue tracker

Issues and specs are Markdown files under `.scratch/<feature>/`, committed with the work; pull requests are not a request surface. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels, written as a `Status:` line in the issue file: `needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the root, decisions in `docs/en/design/decisions.md` instead of `docs/adr/`. See `docs/agents/domain.md`.

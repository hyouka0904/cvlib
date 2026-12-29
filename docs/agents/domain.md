# Domain Docs

How the engineering skills should consume this repo's domain documentation when exploring the codebase. Single context.

## Before exploring, read these

- **`GLOSSARY.md`** at the repo root.
- **`docs/en/design/decisions.md`**: this repo's ADRs, one section per decision (`D1`, `D2`, …). Read the ones that touch the area you're
  about to work in.
- **`docs/en/architecture.md`**: the modules and what may depend on what.

If `GLOSSARY.md` doesn't exist, **proceed silently**. Don't flag its absence; don't suggest creating it upfront. The `/domain-modeling` skill
(reached via `/grill-with-docs` and `/improve-codebase-architecture`) creates it lazily when terms actually get resolved.

## Where a new ADR goes

There is no `docs/adr/`; don't create it. When a skill says to write an ADR, append the next `D<n>` section to `docs/en/design/decisions.md`
**and** `docs/zh-TW/design/decisions.md`, with background, decision, alternatives and trade-offs like the others. Then run
`pytest tests/test_docs.py`.

## Use the glossary's vocabulary

When your output names a domain concept (in an issue title, a refactor proposal, a hypothesis, a test name), use the term as defined in
`GLOSSARY.md`. Don't drift to synonyms the glossary explicitly avoids.

If the concept you need isn't in the glossary yet, that's a signal: either you're inventing language the project doesn't use (reconsider) or
there's a real gap (note it for `/domain-modeling`).

## Flag ADR conflicts

If your output contradicts an existing decision, surface it explicitly rather than silently overriding:

> _Contradicts D28 (new tasks are kits on one shared trainer), but worth reopening because…_

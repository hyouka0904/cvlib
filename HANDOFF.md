# HANDOFF

## Task goal
Plan cvlib: an object-detection paper-reproduction and benchmark framework (pure PyTorch) with a web GUI for component editing, experiment scheduling, and image/video annotation and inference.

## Completed items
- `docs/PLAN.md` v0.1 draft: decisions, scope, architecture, core framework design, benchmark rules, hardware and platform (Linux + Windows), scheduler, web GUI, annotation tool (§8.3), multi-user hooks, Apache-2.0 licensing, weight and data storage, repo layout, phases, risks.
- `CLAUDE.md` with Git commit guidelines and handoff notes.
- Home page design (§8.1) with a mockup: https://claude.ai/artifact/ESsC1KRJMWUwYNqXuWpRAG

## Unfinished items
- Nothing is committed yet (by request).

## Key decisions
- Detection only in phase 1; pure PyTorch, own framework; Apache-2.0.
- Hardware-agnostic; Windows supports single GPU, multi-GPU DDP on Linux only.
- Web GUI (FastAPI + React), single user now with multi-user hooks.
- Weights and datasets never go into the repo.
- Global overview home page, dark theme by default (light available), mobile only for monitoring experiments.
- UI in English (default) and Traditional Chinese from v1.
- FCOS as the classic baseline (RetinaNet in the second batch).
- Python 3.12 (supports 3.10-3.13) with uv; React + TypeScript + Vite, shadcn/ui, TanStack Query, Zustand, React Flow, Konva, ECharts, react-i18next.
- Experiment logging: built-in DB + TensorBoard, with a logger interface for future MLflow/W&B adapters.

## Test commands and results
None yet (planning only).

## Next steps
- Planning is complete; commit the plan when Charles approves, then start P1 (core framework).

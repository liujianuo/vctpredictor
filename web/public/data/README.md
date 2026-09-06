# `web/public/data/` — bundled presentation artifact

`predictions.json` in this directory is a **placeholder**, not a second
source of truth.

- It is a byte-identical, **deliberately committed** copy of the P7b
  fixture `tests/fixtures/presentation/dev_artifact.json` (repo root). The
  one canonical wire schema lives at `presentation/contract.schema.json`
  (repo root) and is read in place — nothing under `web/` duplicates it.
- It stands in for what P23's real scheduled export will write to this
  same path. Until then, this committed copy is the only artifact the
  repo has, which is expected (roadmap P8, presentation_layer.md §11).
- Local development flow (§11): run
  `python -m drivers.export_predictions` (once P22/P23 point it here),
  which **overwrites** this file, then `npm run dev`.
- It is intentionally **not gitignored**: Stage 1 deploys read the
  committed copy at `next build` time, and the data-access module
  (`web/src/data/loadArtifact.ts`) validates it at the boundary against
  the canonical schema. A schema-invalid or missing file fails the build
  loudly rather than shipping a page rendered from half-valid data.

# CLAUDE.md — bouba_sens

Project-level guidance for Claude Code. See `README.md` for the full
scientific framing.

## Project

**bouba_sens** — TMLR-track benchmark for the bouba/kiki cross-modal
plasticity phenomenon, developed under the **GENIAL framework** at
**Hypneum Lab**. Studies how a 5-modality agent (audio, vision,
tactile, gravity, force) reorganises itself when one channel is lost
or degraded.

Three hypotheses with thresholds registered **locally** (git-dated design spec
2026-04-20, commit `87f723f`; `docs/osf/` amendments v0.4–v0.6 were
never filed on OSF — `10.17605/OSF.IO/Q6JYN` is dream-of-kiki H1–H4
only, issue #20):

- **B-1** — Congenital gap (lesion pre-training > lesion post-conv)
- **B-2** — MI migration (post-lesion MI rise)
- **B-3** — Perceptive/proprioceptive asymmetry (magnitude)

## Status

- **B-3 final (PI 2026-10-27)**: Gaussian world, network that learns
  (straight-through emission): no lesion effect (interaction p = 0.49,
  tag `prereg-b3-lesion-interaction-20261027`), only the query-modality
  effect built by the world; mock inconclusive, not retried.
- **ERRATUM ADR-0024 (2026-10-26)**: with the default settings the
  network does not learn the task (Phase-1 loss at ln 4, Me1 at chance).
  Every B-1/B-2/B-3 result below was measured in that regime; read them
  as such. No number deleted.
- **HEAD v0.5.11**, 32 ADR files (numbers 0001–0027, 0006 and 0025
  absent from `main`, seven shared, index `docs/adr/README.md`).
  Test count: `uv run pytest --collect-only -q tests/unit tests/smoke`.
- **B-3 v2 (ADR-0023, Accepted 2026-10-26)**: with a linear probe
  (positive control met), the preregistered rejection of symmetry is an
  asymmetry built by the worlds (unequally informative modalities), no
  lesion effect; H0 was ill-posed. Lesion × query interaction test is
  preregistered separately. The v1 reading below is historical.
- **B-3 v1 uncalibrated** (requalified 2026-10-25, ADR-0021, issue #22):
  the 5–6× magnitude stands but the 0.02 threshold was never compared
  with a null; no compatibility or rejection verdict before a paired
  calibration of the median. The "architectural property" reading is
  withdrawn (entropy proxy, ADR-0014/0015) — do not describe B-3 as
  an architectural invariant, nor as a PASS.
- **B-1 non-test** (decision of 2026-11-07, issue #24, ADR-0024):
  measured in a regime where the network does not learn the task;
  reported as non-test / not measurable in a section of the methods
  note, with no TOST. *Earlier:* FINAL Retract (Q3+ 10-seed, ADR-0019),
  reformulation landed in manuscript.
- **B-2 non-test / not measurable** (decision of 2026-11-07, issue #24,
  ADR-0024); see also ADR-0019 E1.3c-ter. *Earlier:* Null (Kraskov +
  MINE agree within 0.1 bit), not conclusive on the Studyforrest bridge.
- **TMLR submission BLOCKED** (ADR-0019, ADR-0024) — critic-review gate
  pending.
- **N12 subgroup replication** DONE — **LOST 0/2** at Bonferroni
  α=0.025 (ADR-0019); reformulation = full retract (landed).
- Earlier landmarks: Sprints 0–10 closed 2026-04-21 (v0.5.0-final),
  Amedi dose-response curve (B-1 peak @ LOCK_AFTER=100), nerve-wml
  v1.5.3 methodology bootstrap CI, paper §5.5 populated (now under
  reformulation).

## Tech stack

- Python **3.14**, `uv` package manager (PEP 668)
- pytest (+ hypothesis, pytest-cov, pytest-xdist)
- numpy / scipy / matplotlib for the benchmark + figures
- Tied to `nerve-wml` (methodology bootstrap), `kiki_oniric.axioms`
  (DR-0..DR-4)

## Key layout

| Path | Purpose |
|------|---------|
| `src/bouba_sens/` | Benchmark engine, lesions, metrics |
| `tests/{unit,property,smoke,integration,empirical,golden}/` | Test pyramid — see `tests/CLAUDE.md` |
| `docs/adr/` | 32 ADR files (0001–0027, 0006/0025 absent, seven shared, index `README.md`) |
| `docs/paper/` | TMLR draft + §5.5 reformulation drafts |
| `docs/osf/` | Pre-registration amendment drafts (git-dated, never filed on OSF) |
| `docs/milestones/` | Sprint closing notes |
| `docs/superpowers/` | Plans / brainstorms |
| `reports/` | Per-version aggregates, curves, MANIFEST |
| `configs/` | Grid + world configs |
| `scripts/` | Run/orchestration helpers |

## Commands

```bash
# Sync env
uv sync

# Full test suite
uv run python -m pytest tests/ -x

# Single bucket (fast iteration)
uv run python -m pytest tests/unit/ -x
uv run python -m pytest tests/smoke/ -x

# CLI (mirror README for exact invocations)
uv run python -m bouba_sens.cli --help
```

## Gotchas

- **Multi-seed first-class** (post-Q3 lesson). Single-seed or
  under-seeded qualitative claims are barred from publication; the
  rule was adopted portfolio-wide (nerve-wml, dream-of-kiki, here).
- **Real vs synthetic** datasets must be banner-tagged in every
  reported figure — the 4.5-modal Studyforrest Phase-2 bridge is the
  real anchor; 5 worlds are synthetic.
- **Threshold-lock**: B-1 ≥ 0.05, B-2 ≥ 0.10, B-3 ≥ 0.02 — locked
  in git before the campaign (not on OSF), unchanged across all
  ADRs. Do not touch.
- **Critic before ship** (paper-submission gate): mandatory
  independent review prior to TMLR/NeurIPS submission. Validated by
  the Sprints 10/11 review catching 1 MAJOR contradiction.

## Hypneum Lab naming

- Lab = **Hypneum Lab** (post-pivot 2026-04-20)
- Framework = **GENIAL** (descriptive acronym, not a brand)
- Never write "GENIAL LAB" or "Hypneum" alone.

## Closest CLAUDE.md wins

Nested `src/CLAUDE.md` and `tests/CLAUDE.md` exist and
take precedence inside their subtrees.

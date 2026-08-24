# Project: Idea #1 — "Same loop, two verifiers"
Pixel-grounded recursive harness improvement over a visual agent, with the verifier as the experimental variable.

**North star:** cool, real, works, novel — a DGM/AIDE-style outer loop that rewrites a visual agent's harness, run twice (objective pixel verifier vs good-faith VLM judge), showing verifier quality determines whether recursion compounds or corrupts. Non-artificial task track (real SVG assets: emoji/flags/icons) alongside procedural scenes.

## Phase status
- [x] Env check + feasibility gates (nested claude -p w/ vision, json-schema, path-scoped Read permissions, 8-way parallel)
- [x] Phase 1: papers+tex+code downloaded, 5 cluster notes written — ALL brief citations verified real; 4 extra adjacent papers (SEAL, ComfyClaw, SIA, RedQueenGM) fetched; SEAL read in full
- [x] Phase 2: DESIGN.md v1.0 final (pre-registered H1-H6, matched-compute controls, isolation model)
- [x] Phase 3: built — taskgen (4 procedural families + emoji/flags/probes), render+metrics+gold (element-matching via renders), llm wrapper (budgets/logging/effort/scoped-Read), ctx (+save_image/load_image), worker isolation (forbidden-pattern scan, target copy-in, hidden-gold shadow tree), evalrun (parallel), meta-agent (sonnet, high effort, archive-scoped Read), outer loop (DGM parent selection, validation ladder, keep-all archive, resumable state), baselines (BoN-5 pixel/judge/medoid/random/oracle), suites (val/test/transfer/probes frozen via band-pass), final_evals, analysis/collect (bootstrap+wilcoxon, divergence trajectories, judge↔gold corr, diversity, hack mining)
- [~] Phase 4: calibration running (v0 on 88 pool tasks) → freeze VAL-12/TEST-30 → pilot_dgdiff (H6 go/no-go)
- [ ] Phase 5: loops — outer.py --arm pixel & --arm judge (seed 1), 8 gens × 2 children, background
- [ ] Phase 6: final evals (best/milestones × test/transfer/probes, v0-judgemode anchor, BoN) + figures (dataviz skill) + Goodhart gallery + harness-diff exhibits
- [ ] Phase 7: REPORT.md + artifact (artifact-design skill)
- [ ] Phase 8: independent fresh-context judge loop → refine → re-judge

## Cost/latency observed
haiku solve ≈ $0.10 / 110s (4 calls); judge feedback ≈ $0.10/call at effort medium (fixed forever); sonnet meta ≈ $0.5-1.5/proposal. Est: pixel run ~$50, judge run ~$105, evals+pilots ~$60.

## Key design commitments (from brief; refine after reading)
- Inner agent solves image→SVG reconstruct/transform tasks; harness = one evolvable Python file with contract `solve(task, ctx) -> svg`
- Arm difference is ONLY the feedback oracle: `ctx.feedback()` = exact pixel/element metrics (arm A) vs VLM judge score+critique (arm B). Both arms may render + look with own eyes. Outer fitness = arm's own verifier on val set. Hidden objective test metric logged for both, reported at end.
- Judge must be GOOD-FAITH strong (rubric, target+candidate side-by-side, CoT) — not a strawman.
- Matched-compute controls from hour one. Procedural gen = contamination defense. Honesty: report which brief-cited papers actually exist.
- Models: inner=haiku4.5, meta=sonnet-5 (maybe opus), judge=sonnet-5 (decide after reading MJ-Bench notes).

## Where things live
papers/<cluster>/, code-refs/, notes/, then argus/ (system code), runs/, reviews/ (judge reports)

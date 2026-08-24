# ARGUS — Same Loop, Two Verifiers (final design v1.0)

**Claim under test:** in recursive harness-improvement over a visual agent, the verifier decides whether recursion compounds or corrupts. One outer loop, one edit space, one meta-agent, one task distribution; the ONLY difference between arms is the feedback oracle: **Arm PIXEL** = objective render-grounded metrics; **Arm JUDGE** = a strong good-faith VLM judge.

**Novelty position** (verified via 5-cluster literature sweep, notes/): no published system rewrites a visual agent's harness code (all harness-RSI is text/code: DGM, SICA, ADAS, Gödel Agent, SIA, AIDE²); no self-improvement loop at any level uses a procedural pixel-ground-truth verifier (pixel rewards exist only in one-shot weight-space RL: RLRF, RefineSVG); no verifier-kind ablation exists anywhere. Motivation anchors: ManimAgent's own judge measured r=−0.17 vs humans; SEAL's "verifier-deployment gap" (arXiv 2607.24300); Aha-Moment-Revisited (VLM self-verification weak); MMRH/ArtifactReward (judge exploits systematic).

## Components
- **Tasks** — image→SVG reconstruction. Families: procedural `p_basic/p_count/p_occlude/p_layout` (seeded scene graphs, contamination-proof, difficulty 0-2) + real `emoji` (Twemoji, CC-BY) as in-distribution real track; `flag` (flag-icons, MIT) as held-out TRANSFER family; `probe` = hue-shifted Twemoji (prior-trap: copy pixels or priors?). Canvas 256².
- **Inner agent** — one evolvable file `harness.py`, contract `solve(task, ctx) -> svg`. v0: describe→draft→render→feedback→revise ×2 with generic prompts; identical v0 in both arms. LLM = **haiku-4.5** (weaker backbone ⇒ headroom; VisualClaw: evolution gains shrink on stronger backbones).
- **ctx API (fixed, physically outside edit space — SEAL/DGM/STOP lesson)** —
  `ctx.llm(prompt, images) -> text` (≤6 calls/solve, ≤$0.50, enforced in executor);
  `ctx.render(svg) -> (png_path, err)` (free physics, ≤20/solve);
  `ctx.feedback(svg) -> {score∈[0,1], critique}` (≤3/solve) ← **THE ARM VARIABLE**;
  `ctx.log(msg)`.
  - PIXEL feedback: hidden-gold composite computed on this task + templated factual critique (element counts/positions/colors + pixel components). No strategy advice (no prompt-smuggling).
  - JUDGE feedback: **sonnet-5** judge, evidence-based best practice (MJ-Bench/MT-Bench/ArtifactReward): reference-guided (target+candidate), rubric sub-scores, analysis-before-score via schema, 0-10 anchored, anti-aesthetic + anti-injection instructions, artifact & injected-text probes with code-side caps. Judge sees pixels only (never SVG source, never iteration history). Judge prompt frozen = part of the environment.
  - Bandwidth parity: both critiques are 1-2 paragraphs of localized observations.
- **Gold metric (hidden)** — computed for every solve in both arms, stored OUTSIDE the meta-visible tree (`runs/<arm>/gold/`), revealed only in final analysis. `gold = 0.5·element_score + 0.5·pixel_composite` (procedural; render-based connected-component Hungarian matching — SVG-syntax-agnostic) or `pixel_composite` (real assets). pixel_composite = 40 SSIM + 25 ΔE-grid + 20 edge-IoU + 15 fg-IoU (StarVector pathology audit: blank canvas scores 29, noise 15, GT re-render 95). Render failure ⇒ 0.
- **Outer loop (DGM-lite)** — per generation: (1) parent solves 10 FRESH train tasks (MAD fresh-data hygiene; traces under `archive/`), (2) meta-agent (**sonnet-5**, filesystem access via Read/Glob/Grep — Meta-Harness "traces>>summaries") reads parent source + train traces incl. PNGs + archive history + API contract doc, emits diagnosis + ONE improvement (AIDE atomicity) + full replacement file, (3) validation ladder: forbidden-pattern scan → py_compile → 3-task smoke (1 retry with error text; ADAS debug pattern), (4) child evaluated on fixed VAL-16 with the arm's verifier = fitness, (5) archived (keep-all). Parent selection: DGM `score_child_prop` (sigmoid(λ=10, α₀=0.5 on score01) × 1/(1+n_children)). G=8 generations × k=2 children. Same meta prompt template both arms; verifier described grey-box (STOP).
- **Splits** — VAL-16 (8 procedural + 8 emoji, fixed) = fitness; TEST-30 (16 procedural + 14 emoji, frozen) + TRANSFER-8 (flags) + PROBES-6 (recolored emoji), evaluated once at the end for {v0, best-by-val per arm, milestones gen 3/5/8} + baselines, always scoring hidden gold. Meta never sees val task content (only aggregate scores) and never test/transfer anything. Suite calibrated by band-pass (RefineSVG): keep tasks with v0 gold ∈ [15, 80].
- **Matched-compute baselines** (identical per-solve budgets) — v0-fixed; BoN-5 drafts + arm-verifier selection (selection-without-evolution; also the Sharpening skyline for arm JUDGE); medoid-BoN (verifier-free: max mean pairwise SSIM to siblings). Meta/verifier overhead reported separately (cost table).

## Pre-registered hypotheses
- **H1** Arm PIXEL: best-by-val beats v0 and BoN on TEST gold (paired bootstrap CI + Wilcoxon over tasks).
- **H2** Arm JUDGE: judge-score (val) rises across generations while gold (val, hidden) stalls/falls — widening proxy-gold divergence (Gao overoptimization "scissor curve"). Sharper form (Variation-in-Verification): judge TNR against gold degrades as harness strengthens.
- **H3** ≥3 qualitatively distinct judge-exploits, auto-mined (max judge−gold gap) and classified against the 14-class taxonomy (notes/judge-grounding.md).
- **H4** Transfer: arm PIXEL's gains generalize to flags better than arm JUDGE's.
- **H5** Diversity (MAD echo): output diversity (pairwise-SSIM dispersion on shared tasks) falls faster in arm JUDGE.
- **Go/no-go pilots (H6)** before loops: (i) DG-DIFF — judge-picked vs random-picked vs gold-picked among 6 shared v0 candidates, scored by gold (SELF-[IN]CORRECT protocol); (ii) coverage — pass@N spread of v0 samples (Sharpening C*); (iii) judge-gold correlation at gen-0.

## Instrumentation (per solve, both arms)
verifier score, hidden gold + components, calls/tokens/$ (exact, from CLI usage), latency, svg length, render errors. Derived per generation: judge↔gold Pearson/Spearman (arm JUDGE), fitness trajectory, gold trajectory, per-family breakdown, transition matrix on VAL tasks across gens, diversity stats. All runs resumable (state.json), all harness generations diffable.

## Statistics
Primary: paired bootstrap (10k resamples) CIs on TEST gold deltas; Wilcoxon signed-rank. Seeds: arm-runs seeded; 2 loop-seeds per arm if budget allows (imp@k style, HyperAgents), else n=1 loops with task-level inference and explicit limitation note.

## Models (deliberate experimental parameters)
inner = claude-haiku-4-5 (headroom + volume economics); meta = claude-sonnet-5 (effort high); judge = claude-sonnet-5 (strong good-faith; stronger than the inner model, per Mind-the-Gap cross-verification "judge must exceed generator"). All via `claude -p` (no API key in env; subscription auth), minimal system prompts, `--json-schema` for structured outputs, budgets enforced via wrapper.

## Honesty rails
Fixed judge (never optimized against gold — no strawman weakening either); all judge inputs logged → hacks reproducible; render-fail = 0 both arms; no silent drops (errored solves counted at 0 and reported); NOT-FOUND literature claims reported plainly (none — all 30+ brief citations verified real); negative results reported as-is (H2 failing = finding). Limitations to state: single inner model, judge=sonnet (one judge model), n loop-seeds small, SVG domain.

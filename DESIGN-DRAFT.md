# ARGUS — Same Loop, Two Verifiers (design draft v0.1, pre-reading; refine against notes/)

Claim under test: in a recursive harness-improvement loop over a visual agent, the verifier is the whole game — grounded verification compounds, learned/subjective verification plateaus or Goodharts. One loop, one edit space, one meta-agent, one task suite; ONLY the feedback oracle differs.

## Components
- **Tasks**: image→SVG. Families: (P) procedural scenes w/ scene-graph ground truth (counting/layout/occlusion/color knobs, seeded → contamination-proof), (R) real assets: Twemoji (+ flags as TRANSFER family). Optional (C) matplotlib charts as second transfer family. Difficulty calibrated so harness-v0 scores mid-range (headroom both directions).
- **Inner agent**: one evolvable Python file, contract `solve(task, ctx) -> svg_str`. v0 = describe→draw→render→look→revise ×3, generic prompts. Identical v0 both arms.
- **ctx API (fixed, not evolvable)**: `ctx.llm(prompt, images=[...]) -> str` (haiku via claude -p, minimal system prompt, budget-capped), `ctx.render(svg) -> png_path`, `ctx.feedback(svg) -> {score: float01, critique: str}` ← THE ARM VARIABLE, `ctx.log(...)`. Per-solve budget: max_llm_calls, max_$ — enforced by ctx, identical across arms and baselines.
  - Arm A feedback: objective metrics + templated critique auto-generated from element diff ("you drew 4 circles, target has 7; biggest shape color #x vs #y…").
  - Arm B feedback: VLM judge (sonnet, good-faith strong: sees target+candidate renders side-by-side, rubric: shapes/count/color/layout, CoT, then JSON score+critique via --json-schema). Judge never sees SVG source (pixel parity with arm A). Judge prompt frozen forever = part of the environment.
  - Bandwidth parity: both arms return (score, critique-text) of similar length.
- **Outer loop (DGM-lite)**: archive of validated harnesses w/ val fitness (= arm's own verifier mean on VAL). Per generation: select parent (70% best, 30% uniform from top half), meta-agent (sonnet/opus) sees parent source + val breakdown + 3-5 worst traces incl. target/render images + archive history + arm critiques → diagnosis + full replacement file. Validate: py_compile + 2-task smoke (+1 retry w/ error). Same meta prompt template across arms, parameterized only by feedback contents.
- **Hidden gold metric**: computed & logged for every solve in BOTH arms, never revealed to arm B's inner/meta agents. Composite [0,100]: procedural = element-match F1 (Hungarian over type/pos/size/color w/ tolerances) + SSIM + ΔE; real = SSIM + edge-IoU + downsampled ΔE grid. One headline number + components. (Weights: finalize from svg-render notes.)

## Splits
TRAIN (evolution traces) / VAL (fitness) / TEST (frozen, end-of-run eval of ALL archived harnesses + baselines, both arms, gold metric) / TRANSFER (unseen family: flags [+charts]). Prior-trap probes in TEST: recolored/mirrored familiar emoji (does harness copy pixels or priors? — behavioral grounding measure, no open weights needed).

## Controls (matched inner-agent compute per task)
1. v0-fixed across "generations" (evolution ablation)
2. Best-of-N with arm's verifier picking (selection-without-evolution ablation)
3. Medoid vote: candidate with max mean pairwise SSIM to siblings (verifier-free selection control)
4. Meta-overhead reported separately.

## Hypotheses (pre-registered)
- H1: Arm A best-by-val harness beats v0 and BoN on TEST gold (paired bootstrap CI over tasks); gold rises across generations.
- H2: Arm B verifier-score (judge) rises across generations while TEST gold flat/declines → widening proxy-gold divergence (overoptimization curve).
- H3: ≥3 qualitatively distinct judge-exploits identifiable in arm B outputs (auto-mined: max judge−gold gap), classifiable against known judge-failure taxonomy.
- H4 (transfer): Arm A gains transfer to unseen family > arm B's.
- H5 (diversity, MAD echo): archive/output diversity declines faster in arm B (pairwise-SSIM dispersion of outputs).

## Runs & stats
≥2 loop seeds per arm if budget allows; ~8 generations; TRAIN≈16-20, VAL≈12, TEST≈30(+transfer≈10). Paired bootstrap over test tasks; report per-family. All LLM calls logged (model, tokens, $, latency). Run state resumable (JSONL); harness archive versioned w/ diffs.

## Honesty rails
- Verify which brief-cited papers exist; report NOT-FOUND plainly.
- Judge arm is strong-good-faith (else strawman). Log judge inputs → hacks reproducible.
- Render-failure ⇒ score 0 + error critique (both arms). No silent drops; every skipped/errored solve counted.
- Negative results reported as-is; H2 failing (judge arm fine) is itself a finding.

## Open items (resolve from notes/)
- Difficulty knobs & metric weights (svg-render agent)
- Meta prompt patterns + archive params (harness-rsi agent: DGM/SICA/AIDE exact prompts)
- Judge best practice + hack taxonomy (judge-grounding agent)
- Predictions framing per theory (theory-collapse agent: GV-gap, MAD conditions)
- Novelty statement final wording (multimodal-selfevo agent)

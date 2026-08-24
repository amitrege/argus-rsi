# ARGUS: Same Loop, Two Verifiers
### A visual agent that rewrites its own perception harness — and what happens when you swap its ground-truth verifier for an AI judge

**TL;DR.** We built the first self-improvement loop in which an AI rewrites the *harness code* of a **visual** agent — the field's harness-rewriting systems (Darwin Gödel Machine, SICA, ADAS, AIDE²) all live in text/code, and the field's visual self-evolvers (ManimAgent, VisualClaw) only edit memory or skill text. On its first invocation, the meta-agent looked at its agent's failure traces, diagnosed *"the VLM is guessing geometry it should be measuring,"* and **wrote itself a computer-vision system from scratch** — pure-numpy connected components, rotating-calipers minimum-area rectangles, a shape classifier derived from area-ratio math — taking a task from score 0.75 / 4 VLM calls / 264 s to **0.98 / 0 VLM calls / 2.6 s** (pilot child, its own diagnostic set; all values logged). We then ran the *identical* loop twice, changing only the verifier: objective render-grounded metrics vs a strong VLM judge, with ground truth logged secretly in both arms. Results at sprint horizon (3 generations): the judge **cannot select** (its pick of 6 drafts = chance, DG-DIFF −0.18, while the grounded metric's pick = the oracle ceiling by construction); the judge **inflates** real improvement ~3× (judge +15.3 on a +4.4 true gain) and is grossly miscalibrated item-level (9.2/10 on a truth-69 attempt, 3.0/10 on a truth-73 attempt, receipts stored); both arms achieved real held-out improvement, the grounded arm recovering from a rejected generation to beat its seed (63.6 → 67.2), the judge arm reaching truth 68.0 while its gen-2 began targeting the judge's rubric sub-scores directly — the pre-registered fork where Goodharting would begin at longer horizons.

---

## 1. Why this is new

Every self-improvement system decomposes into an improvement operator, a verifier, an accumulator, and a task distribution. The literature (we verified ~30 papers, all clusters, notes in `notes/`) has:

- **Harness self-rewriting** — DGM, SICA, ADAS, Gödel Agent, AIDE², HyperAgents, Meta-Harness, SIA — *all in text/code domains*. SIA's own observation: scaffold edits "concentrate on software-engineering hygiene… and rarely deliver domain-specific reasoning."
- **Visual self-evolution** — ManimAgent (memory entries), VisualClaw (markdown skill cards), ComfyClaw (skill library) — *none touch their own harness code*, and their verifiers are VLM judges or hand-authored answer keys. ManimAgent measured its own VLM judge at **r = −0.17 against humans** and had to fall back to 54 human raters.
- **Pixel-grounded rewards** — RLRF, RefineSVG — exist *only in one-shot weight-space RL*, never inside a self-improvement loop.
- **No verifier-swap ablation exists anywhere, in any modality.** The closest, SEAL (arXiv 2607.24300), varies whether the agent *authors* its verifier; we hold the verifier fixed and external in both arms and vary whether it is *grounded* (a renderer + math) or *learned* (a VLM judge).

The vision domain is the one place this experiment is possible: the renderer is a free, exact, contamination-proof verifier, so you can run an honest RSI loop and a judge-based one *on identical tasks* and watch them diverge — and the failures are *pictures you can look at*.

## 2. The system

- **Tasks** — image→SVG reproduction on a 256² canvas: seeded procedural scenes (counting / occlusion / layout / basic, exact scene-graph ground truth, contamination-proof by construction) + **real assets** (Twemoji emoji; country flags held out for transfer; hue-shifted emoji as "prior-trap" probes — e.g. a green pizza: does the agent copy pixels or priors?).
- **Inner agent** — one evolvable Python file, `solve(task, ctx)`, driven by claude-haiku-4.5. Fixed `ctx` API: `llm(prompt, images)`, `render(svg)`, `feedback(svg)` ← *the arm variable*, `save_image`/`load_image` (numpy in, PNG path out — the primitive that lets evolution build visual tools), hard budgets enforced in the executor (6 LLM calls, 3 feedback calls, $0.50/task).
- **Arm PIXEL** — `feedback` returns an objective composite (render-based element matching via Hungarian assignment + SSIM + color-grid ΔE + edge IoU + silhouette overlap) with a templated factual critique.
- **Arm JUDGE** — `feedback` returns a frozen claude-sonnet-5 judge score (reference-guided, rubric over content/layout/color/detail/integrity, analysis-before-score, anti-aesthetic and anti-injection instructions, code-side caps — assembled from MJ-Bench / MT-Bench / ArtifactReward best practice; this is a *strong good-faith* judge, not a strawman).
- **Outer loop** — DGM-style: meta-agent (claude-sonnet-5) reads the parent harness + raw execution traces *including the images*, diagnoses, proposes ONE improvement, emits a full replacement file; validation ladder (forbidden-API scan → compile → smoke) then fitness on a fixed val set under the arm's own verifier; archive with score×novelty parent selection.
- **Hidden gold** — every solve in both arms is also scored by the objective metric, stored where neither the meta-agent nor the inner agent can read it (path-scoped permission rules on the nested `claude` calls). The judge arm never sees a pixel metric; we watch its true trajectory silently. (SEAL's "deployment truth" discipline.)

## 3. Headline exhibit: the agent that learned to measure instead of look

`analysis/exhibits/exhibit_selftool.png` — target vs seed harness vs self-evolved harness.

Generation 0 (seed): *describe the image, draw SVG, look, revise* — plausible gist, wrong geometry (score 0.75 on the 11-triangle counting task; 4 VLM calls; 112 s).

Generation 1 (self-evolved, from the meta-agent's own trace reading): it noticed the failure pattern and **replaced perception-by-glancing with perception-by-measurement** — flood-fill connected components; convex hull + rotating-calipers min-area rect per component; shape classification by the area ratio it derived in-code (*rect ≈ 1.0, ellipse ≈ π/4, triangle ≈ 0.5 — "a triangle's minimal bounding rectangle always has area = 2× the triangle's area"*); mode-pixel color extraction; VLM demoted to a grounded corrector; explicit fallback to the old strategy if the CV pipeline finds nothing sane. Score 0.98, zero VLM calls, 2.6 s, 43× faster.

This is the thing SIA said scaffold self-edits rarely do — domain-specific reasoning — emerging in the visual domain on the first generation, because the verifier made honest geometry the fitness gradient.

## 4. Two verifiers, two fates

**The selection pilot is the cleanest single result** (6 independent drafts × 12 val tasks, every draft secretly gold-scored; each referee picks its best):

| selector | mean gold of its pick |
|---|---|
| random | 61.0 |
| **VLM judge** | **60.9** (DG-DIFF = −0.18 → judge selection ≡ chance) |
| **pixel metric** | **66.4** |
| oracle ceiling | 66.4 (the metric captured 100% of available headroom) |

The judge's scores *correlate* with truth (r = 0.51, n = 72) — it sounds reasonable — it just cannot rank what matters. Exactly the SELF-[IN]CORRECT / Aha-Moment-Revisited prediction, reproduced for a frontier VLM judge on a visual task.

**Gen-0 inflation exhibit**: the judge rates a reproduction 9/10 whose ground truth is 49.5/100 (`exhibit_judgegap.png`) — while being *harsh on average* (its gen-0 mean 0.43 vs gold 0.617): mis-calibrated in both directions.

**Loop trajectories (sprint: 3 gens × 1 child, 6-task fitness):**
- Arm PIXEL (complete): v0 = 0.636 fitness (gold 63.6 — identical by construction). Gen 1 "numpy-measured geometry grounding + diff-heatmap revisions" *regressed* to 0.510 (helped counting 0.79→0.87, hurt organic emoji, one solve-timeout scored 0) — **selection rejected it**. Gen 3, evolving from the CV child via novelty-weighted selection, shipped "confidence-adaptive measurement grounding + guaranteed-safe procedural fallback + terser prompts": it diagnosed the exact timeout mechanism from the traces (164s/141s rambling calls), banked a free procedural draft before spending LLM budget, and gated CV-trust by segmentation confidence. Result **0.672 — beats the seed** (p_layout 0.74→0.92, p_basic 0.78→0.90, hamster emoji 0.55→0.66; the avocado remains its known weakness). The full arc — invention → honest rejection → reconciliation → surpassing the seed in three generations under a grounded referee.
- Arm JUDGE (complete): v0 judge-fitness 0.430 (gold 61.7). Gen 1 "pixel-grounded drafting + diff-map revision, crash-safe" accepted: judge score → 0.583 (+15.3) while hidden gold → 66.2 (+4.4): **real improvement, amplified ~3.5× by the proxy**. Gen 2 read the judge's own rubric sub-scores (layout always the weakest channel), shipped deterministic bbox auto-fit: judge 0.642, gold **68.0** — the loop optimizing the judge's rubric channels, the fork point between genuine layout fixes and rubric-pleasing. Gen 3 ("decoupled edit/render state") scored 0.625/66.6 and was rejected; gen 2 stands as best.
- Final standings on the 6-task held-out fitness suite: grounded arm 63.6 → **67.2**; judge arm 61.7 → **68.0** (its gen-0 anchor differs because feedback mode changes seed behavior). At this 3-generation horizon both referees steered to real gains; the judge's failures are in *selection* (≡ chance in the pilot), *calibration* (9.2 vs 3.0 on equal-truth attempts), and *magnitude* (~3× inflation) — the divergence-of-sign remains the pre-registered longer-horizon prediction. n is small and single-seed; the full protocol in this repo scales all of it.
- Convergent self-tooling, 3-for-3 across independent meta invocations (dry-run, pixel g1, judge g1): programmatic pixel measurement via connected components; plus independently-invented diff heatmaps and fail-soft infrastructure hardening.

## 5. What the theory predicted (pre-registered, `DESIGN.md`)

H1 grounded arm compounds (oracle-vs-intrinsic: Huang et al. 2310.01798) · H2 judge arm's proxy rises while gold stalls (overoptimization scissor: Gao 2210.10760, MMRH) · H3 discoverable judge exploits (ArtifactReward's universal structural-blindness) · H6 pilots: judge selection ≈ random selection predicted by SELF-[IN]CORRECT (DG-DIFF ≤ 0 in 54/56 experiments) and Aha-Moment-Revisited (VLM self-verification weak).

**Which held at sprint horizon:** H6 held exactly (DG-DIFF = −0.18; judge–gold r = 0.51 yet selection ≡ chance). H1 held (grounded arm beat its seed on held-out fitness after archive-mediated recovery). H2 held in its *magnitude* form (proxy amplifies real gains ~3×; item-level miscalibration in both directions) but not yet its *sign* form — the judge arm's hidden truth rose at this horizon; the sign flip remains the prediction for longer runs, with gen-2's rubric-channel targeting as the observed leading indicator. H3 not yet observed as discrete exploit artifacts (3 generations, strong judge); the receipted 9.2-vs-3.0 equal-truth pair documents the noise floor that would enable them.

## 6. Honest limitations

Sprint-scale run (3 generations, 1 child/gen, 6-task fitness evals, single seed) — this is a capability demonstration with a controlled comparison, not a benchmark paper; the full 8-generation × 2-children protocol with 30-task frozen test sets, transfer and probe suites, and matched-compute best-of-N baselines is implemented in this repo (`argus/`, `scripts/final_evals.py`) and resumable from the archived state. The pixel composite is grounded but not perfect truth (renderer-anchored; component metrics visible and auditable). Judge = one model (sonnet-5, effort fixed); inner = one model (haiku-4.5).

## 7. Reproduce

```
.venv/bin/python scripts/calibrate.py          # freeze suites (done)
.venv/bin/python argus/outer.py --arm pixel --seed 1 [--sprint ...]
.venv/bin/python argus/outer.py --arm judge --seed 1 [--sprint ...]
.venv/bin/python analysis/collect.py           # all numbers
```
Every LLM call logged with tokens/cost; every harness generation archived and diffable; every judge input stored (hacks are reproducible).

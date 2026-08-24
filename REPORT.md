# ARGUS: Same Loop, Two Verifiers
### A visual agent that rewrites its own perception harness — and what happens when you swap its ground-truth verifier for an AI judge

**TL;DR.** We built the first self-improvement loop in which an AI rewrites the *harness code* of a **visual** agent — the field's harness-rewriting systems (Darwin Gödel Machine, SICA, ADAS, AIDE²) all live in text/code, and the field's visual self-evolvers (ManimAgent, VisualClaw) only edit memory or skill text. In one generation, the meta-agent looked at its agent's failure traces, diagnosed *"the VLM is guessing geometry it should be measuring,"* and **wrote itself a computer-vision system from scratch** — pure-numpy connected components, rotating-calipers minimum-area rectangles, a shape classifier derived from area-ratio math — taking a task from score 0.75 / 4 VLM calls / 112 s to **0.98 / 0 VLM calls / 2.6 s**. We then ran the *identical* loop twice, changing only the verifier: objective render-grounded metrics vs a strong VLM judge. [RESULT SENTENCE — divergence numbers.]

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

[FIGURE: per-generation fitness (each arm's own verifier) with hidden gold overlaid]

- Gen-0 divergence preview (before any evolution): the judge scored a reproduction at **9/10** whose ground-truth score is **49.5/100** (`exhibit_judgegap.png`).
- Selection pilot (6 independent drafts × 12 val tasks, judge picks vs random picks, gold-scored): [PILOT NUMBERS — DG-DIFF, coverage, judge–gold correlation].
- Loop trajectories: [PIXEL ARM: fitness and gold co-move …] [JUDGE ARM: judge score …, hidden gold …].
- [Hack/inflation exhibits if observed, auto-mined by max judge−gold gap, classified against the 14-mode judge-failure taxonomy compiled from ArtifactReward/MMRH/MT-Bench/MJ-Bench.]

## 5. What the theory predicted (pre-registered, `DESIGN.md`)

H1 grounded arm compounds (oracle-vs-intrinsic: Huang et al. 2310.01798) · H2 judge arm's proxy rises while gold stalls (overoptimization scissor: Gao 2210.10760, MMRH) · H3 discoverable judge exploits (ArtifactReward's universal structural-blindness) · H6 pilots: judge selection ≈ random selection predicted by SELF-[IN]CORRECT (DG-DIFF ≤ 0 in 54/56 experiments) and Aha-Moment-Revisited (VLM self-verification weak). [WHICH HELD.]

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

# Multimodal Self-Evolution & VLM Self-Rewarding — Cluster Notes

Compiled 2026-08-23. Verifier-relevant cluster for the RSI-over-visual-harness project.
All six target items were FOUND (including both "possibly misremembered" briefing items — names were correct).
PDFs + TeX sources: `papers/multimodal-selfevo/`. Code: `code-refs/`. Manifest: `notes/multimodal-selfevo-manifest.json`.

---

## 1. ManimAgent — FOUND

**Citation:** "ManimAgent: Self-Evolving Multimodal Agents for Visual Education." arXiv:2606.30296 (June 2026).
Code: https://github.com/jwj1342/Paper2Manim (cloned at `code-refs/manimagent`).
Files: `papers/multimodal-selfevo/2606.30296.pdf`, source in `src-2606.30296/`.

**Summary.** Multi-agent pipeline (Storyboarder → Coder → static checker → sandboxed Renderer → text Reviewer → VLM Reviewer → Visual Reviser) that turns a scientific-paper section into a Manim animation. Novelty: a self-grown, dual-channel Episodic Memory Bank (EMB) carries reflection experience across tasks — no weight updates, no human seeds. Exactly matches the briefing description.

**(a) What evolves:** ONLY memory entries. Positive channel M+ = LLM-distilled success rationales + code excerpt (written when best-of-N VLM score u* >= 85); negative channel M- = LLM-distilled "validated failure patterns" from crash→success transitions (all accepted) and visual-score transitions (gated on delta >= 5 points). Retrieval: all-MiniLM-L6-v2 embeddings, Faiss IndexFlatIP, k+=2 / k-=3, injected as "Reference Examples" (soft) and "Known Pitfalls" (hard) prompt slots. The harness/agent code, prompts, and models are FIXED. Monotone growth; no eviction/capacity bound.

**(b) Who verifies:** A GPT-5.5-family VLM scores n_K=4 rendered keyframes on 3 axes (logical flow, layout/occlusion, pedagogical accuracy), 0–100; drives the visual-reflection loop (auto-pass at 90) and gates memory writes. **Reported judge-reliability problem (load-bearing for us):** VLM–human agreement on 37 paired videos is weak-to-negative — Pearson r = -0.17, Spearman rho = -0.20, pass/fail agreement 0.49, Cohen's kappa = -0.07 (their Table "tab-human-vlm"). They explicitly refuse to use VLM scores as headline evidence because "the reward model is also the judge" (evaluator leakage) and instead use 54 blind human raters. Weak-VLM ablation (Step-3.7-Flash reviewer): Pass@1 84.9 → 80.0, rounds 6.5 → 8.6, quality 3.88 → 3.42.

**(c) Accumulation / persistence:** Memory grown on a 39-task memory-building stream; snapshots frozen at K ∈ {0,50,100,200}; evaluated read-only on 33 disjoint fixed-probe tasks (`--emb-readonly` nulls consolidation). Gains are monotone in K and persist across tasks/domains within the paper-section distribution: Pass@1 62.0→66.7→75.0→84.9. Embedder identity pinned on disk so snapshots can't be silently re-embedded. Compounding is at the level of prompt-injected lessons, not capability composition.

**(d) Eval protocol + baselines:** Fixed-probe snapshot design controls task order, test-time learning, prompt-length (empty slots carry explicit "[No entries available]" markers so prompt structure is invariant). Baselines: VLM-reflection-only; **matched-budget Manim-code RAG** (same encoder, index, truncation budget, in-domain curated corpus — a matched-retrieval-compute control); **Random EMB** (shuffled content, matched count and budget — controls for generic context padding); doc-only RAG; channel/gate/retrieval-depth ablations. Human eval: 54 blind raters, binary usability + five 1–5 Likert dims, 25 audited probe tasks. They do NOT control total accumulated compute of building the memory (memory-building stream cost is extra vs. RAG corpus which is free) — acknowledged via cost-Pareto figure (EMB@200 costs +4 min/task over RAG).

**(e) Reported deltas:** EMB@200 vs EMB@0: Human Pass@1 62.0→84.9, reflection rounds 12.2→6.5, human quality 3.26→3.88. vs matched RAG (83.3/11.4/3.65): modest human-metric gains, large repair-cost cut. Ablations: removing M+ collapses Pass@1 (70.0); removing M- inflates rounds (11.6); ungated M- worse than gated (81.8/8.4/3.64). Per-task cost 36–38K LLM + 20–23K VLM tokens, 19–31 min.

**(f) Open square for us:**
- Evolves *memory content only*; the agent's harness/orchestration code, prompt templates, tool set, and verifier are all hand-fixed. No DGM/SICA-style code rewriting.
- Verifier is a subjective VLM judge that they themselves show is uncorrelated with human quality — they must fall back to human raters. **No procedural/pixel ground truth exists in their task**, so they cannot run an objective outer loop. Our procedural-generation setting (renderer output vs pixel ground truth) closes exactly this hole.
- No verifier-swap ablation (they vary judge *strength*, not judge *kind*).

---

## 2. VisualClaw — FOUND

**Citation:** "VisualClaw: A Real-Time, Personalized Agent for the Physical World." arXiv:2606.16295 (June 2026). UCSC-VLAA + UNC + Google + Berkeley.
Code: https://github.com/UCSC-VLAA/VisualClaw (cloned at `code-refs/visualclaw`). Project: ucsc-vlaa.github.io/VisualClaw. Dataset: HF `UCSC-VLAA/VisualClawArena`.
Files: `2606.16295.pdf`, source in `src-2606.16295/`.

**Summary.** Self-evolving streaming-video agent: (i) edge-side cascaded frame gate (dHash → 128-dim CPU feature → adaptive change gate) cuts VLM API calls ~98%; (ii) skill bank of markdown "skill cards" with hot/cold top-k injection; (iii) per-session memory-augmented LLM evolver distills new skills from batches of failures. Also introduces VisualClawArena, a 200-scenario multimodal *agentic* benchmark with executable checkers. Matches the briefing ("skill-bank evolution from failures for streaming video QA").

**(a) What evolves:** Text skill bank S (markdown cards: name, one-line description, numbered procedural body, anti-pattern section) + episodic memory M_v (correct examples stored as dense embeddings). Evolver E (Claude Haiku 4.5) fires after N_evo=15 failures: ΔS = E(S, D_fail, M_v); two memory-conditioning variants (`Cat.` concatenation vs `Guide` guided prefix). Bank hygiene: (F1) token-Jaccard dedup, (F2) per-skill utility tracking + pruning of below-mean-accuracy skills ("self-healing"). Seed bank K_seed=12 bootstrapped by the same evolver on a held-out probe run. VLM weights, cascade gate code, and agent scaffold are FIXED ("the agent scaffold remains static after deployment" is the gap they address only at the skill/memory layer).

**(b) Who verifies:** Ground-truth answer keys (MC accuracy) for video-QA failure detection; for VisualClawArena, **executable checkers (`check_*.py`) score the final workspace state, with scoring outside the agent**. So the evolution signal is objective and label/programmatic — but it is *task-label* grounded, not pixel grounded, and requires benchmarks with answer keys. No judge-reliability issue reported for evolution; benchmark curation uses Gemini 3.1 Pro for timestamp grounding and a text-only leakage gate (paired with-clip/without-clip runs, keep if <40% text-solvable and Δ>=0).

**(c) Accumulation:** Skills accumulate across the task stream per benchmark/deployment; utility-based pruning prevents monotone bloat; hot/cold injection bounds prompt cost by k not |S|. Inherits MetaClaw's support/query separation + versioning protocol. Gains persist within a stream; cross-benchmark transfer not the headline claim. Notably, on the stronger GPT-5.2 backbone most evolution variants do NOT beat Plain on average (only `Guide` +1.27%) — self-evolution gains shrink as the backbone strengthens.

**(d) Eval protocol + baselines:** 4 video-QA benchmarks (EgoSchema, EgoPlan-Bench, Video-MME long, NextQA) x 2 VLMs (Gemini 3 Flash, GPT-5.2); ablation ladder Plain/Seed/+Evolve/+SkillMemCat/Cat./Guide under identical cascade budget (matched frame budget K=8; matched-budget comparisons vs Uniform-8). VisualClawArena: Codex (GPT-5.5) and Claude Code (Sonnet 4.6) backends, macro scenario accuracy over 200 scenarios / 3,106 steps, evolution vs matched no-evolution baselines.

**(e) Reported deltas:** Video-QA: avg +3.85% (Guide vs Plain), peak +15.80 (EgoSchema/Gemini); Uniform-8+FullEvo adds +3.50 to +13.00. Cost: -98% API cost vs full-frame upload (peak -99.3% Video-MME), -25.9% vs Uniform-8; 1-hour stream: ~3,600 → 5–20 calls. Arena: +2.9 (Codex) / +3.2 (Claude Code) macro accuracy vs no-evolution Cascade-8; +5.4/+5.3 on hard scenarios; -9.5% cost vs Uniform-8.

**(f) Open square for us:**
- Evolves declarative *text skills*, not executable harness code; the pipeline (gate, retrieval, evolver prompts) is hand-written and static.
- Evolution signal needs ground-truth answer keys or hand-authored per-scenario checkers; no procedural generator producing unlimited (task, pixel-ground-truth) pairs.
- Their VisualClawArena checkers verify workspace files, not rendered pixels; nothing closes the render→compare-to-target loop.
- No verifier-kind ablation; no analysis of what happens when the objective checker is replaced by a VLM judge.

---

## 3. CSR — Calibrated Self-Rewarding Vision Language Models — FOUND

**Citation:** Zhou et al., "Calibrated Self-Rewarding Vision Language Models." arXiv:2405.14622 (May 2024; NeurIPS 2024). Code: https://github.com/YiyangZhou/CSR (cloned at `code-refs/csr`).
Files: `2405.14622.pdf`, source in `src-2405.14622/`.

**Summary.** Self-rewarding for LVLMs with a *visual calibration* term: sentence-level beam search where each sentence's reward R(s) = λ·R_I(s) + (1-λ)·R_T(s); R_T = model's own sentence probability (instruction-following), R_I = CLIP-score image-response relevance. Best/worst cumulative-reward responses form DPO preference pairs; iterate (reference model = previous iteration). Motivation: naive Self-Rewarding (2401.10020) applied to LVLMs inherits modality misalignment — the self-judge ignores the image.

**(a) What evolves:** Model WEIGHTS (LoRA DPO, LLaVA-1.5 7B/13B + Vila; ~13K LLaVA150k prompts, 3 iterations, 3.5–5 h on one A100). Prompts/architecture fixed.

**(b) Who verifies:** The model itself (token probabilities) calibrated by a frozen CLIP encoder — i.e., a *hybrid self-judge + embedding metric*, not an external VLM judge and not a human. Key documented failure mode of the uncalibrated alternative: pure self-rewarding overlooks visual input (their theory section: λ<1 provably increases attention on image signals under their assumptions). CLIP-score is itself a learned, gameable proxy (they do not report CLIP-judge reliability stats in the live text; an agreement analysis vs GPT-4V/humans exists only as commented-out draft text in the TeX — do not cite it).

**(c) Accumulation:** Iterative fine-tuning; performance improves monotonically over 3 iterations (their claim: "continuously improving performance over iterations"); gains persist in weights and transfer across benchmarks. Compounding is bounded — deltas shrink by iter 3 (appendix iter-1 vs iter-4 rows show saturation on POPE/CHAIR).

**(d) Eval protocol + baselines:** MME, SEEDbench, LLaVA-W, MMBench, MM-Vet; SQA-I, VisWiz, GQA; POPE, CHAIR. Baselines: vanilla Self-Rewarding (Yuan et al. protocol ported to LVLM), Vlfeedback, LLaVA-RLHF, POVID, RLHF-V; same backbone and data budget across methods (matched data, not strictly matched FLOPs — beam-search generation is extra compute vs data-driven baselines).

**(e) Reported deltas:** Up to +7.62% average improvement over existing methods; e.g., LLaVA-1.5-7B: LLaVA-W 63.4→71.1, MM-Vet 30.5→33.9, beats vanilla self-rewarding on essentially all rows.
**Attention-shift finding (the one flagged in our briefing):** post-CSR, attention maps show *increased attention mass on visual tokens* and reduced over-reliance on context text, and more so than vanilla self-rewarding (their Fig. "attention.pdf", Sec. answering RQ4). I.e., iterated self-rewarding with a visual-grounded reward term measurably redirects the model toward the visual modality — a mechanistic argument that the *reward's grounding* (their λ·R_I) determines whether iterations drift linguistic or stay visual. Directly supports our thesis that verifier grounding, not the loop itself, is the load-bearing choice.

**(f) Open square for us:** Weight-space self-improvement of a chat VLM; no agent, no harness, no code generation, no rendering loop. The "verifier" is an embedding similarity, not pixel ground truth. Nothing accumulates outside the weights.

---

## 4. Vision-SR1 — FOUND

**Citation:** Li et al., "Self-Rewarding Vision-Language Model via Reasoning Decomposition." arXiv:2508.19652 (Aug 2025; ICLR camera-ready formatting). Code: https://github.com/zli12321/Vision-SR1 (cloned at `code-refs/vision-sr1`).
Files: `2508.19652.pdf`, source in `src-2508.19652/`.

**Summary.** GRPO RL where each response must emit `<visual_reasoning>c</> <think>t</> <answer>a</>`. Self-reward for the visual half: re-prompt the SAME (frozen-during-rollout) policy with only (c, q) — no image; if it recovers the ground-truth answer a*, the perception c is deemed self-contained and earns r_visual = 1. Total reward = answer accuracy + visual self-reward + format terms, with decoupled advantages. Matches the briefing exactly ("checks whether its own visual description suffices to answer without the image").

**(a) What evolves:** Model WEIGHTS (GRPO, 200 steps on self-built Vision-SR1-47K; Qwen2.5-VL-3B/7B, Mimo-VL-7B; 72B LoRA variant in comments).

**(b) Who verifies:** Ground-truth answer keys anchor BOTH rewards — the "self" part is that the policy is its own sufficiency-prober, but correctness is checked against a*. So it is a self-*probing*, label-*grounded* verifier — cleverly avoids an external reward model while staying objective. Eval-time judging of free-form answers uses Gemini-2.5-Flash as a human proxy. Reward-hacking note: their LSR analysis says adding the visual-reward supervision reduces caption reward hacking vs answer-only rewards.

**(c) Accumulation:** Standard RL persistence in weights; the self-reward "adapts dynamically as the model improves" (evaluator improves with policy). Single training run; no cross-task memory or repeated outer loops.

**(d) Eval protocol + baselines:** MMMU, MMMU-Pro, RealWorldQA, VisNumBench, MathVerse, MATH-Vision, HallusionBench; plus spatial-reasoning/ViLP shortcut robustness and a proposed Language Shortcut Rate (LSR) metric. Fair-comparison control: Vision-R1 re-trained on the SAME 47K data (matched data/compute baseline); Perception-R1/Visionary-R1 cited but not re-trained (undisclosed external supervision).

**(e) Reported deltas:** Avg over 7 benchmarks vs matched Vision-R1: 3B 47.1→48.8, 7B 50.7→52.2, Mimo-VL-7B 46.0→49.5 (zero-shot 41.5→52.2 for 7B). Reduced LSR; improved HallusionBench (7B 66.6→68.9).

**(f) Open square for us:** Pure weight-space RL on single-turn VQA; no agent loop, no code, no rendering, no persistent artifact. Its decomposition trick (probe whether an intermediate representation suffices downstream) is a reusable *verifier-design pattern* we could borrow for harness-level checks (e.g., does the harness's scene description alone reproduce the target?), but the system itself occupies a different square.

---

## 5. Self-Rewarding Language Models — FOUND (lineage)

**Citation:** Yuan et al., "Self-Rewarding Language Models." arXiv:2401.10020 (Jan 2024, Meta/NYU). Files: `2401.10020.pdf`, source in `src-2401.10020/`.

**Summary (light read).** Origin of the self-rewarding lineage: the LM acts as both generator and LLM-as-a-Judge reward model; iterative DPO (M1→M3 from Llama-2-70B) improves both instruction following and self-judging; 3 iterations beat Claude 2 / Gemini Pro / GPT-4-0613 on AlpacaEval 2.0. Key conceptual move: the reward model is not frozen — it improves with the policy. Everything downstream (CSR, Vision-SR1, Agent0-VL) is a response to its central weakness in multimodal settings: an ungrounded self-judge drifts toward its own linguistic priors (CSR shows this as modality misalignment; ManimAgent shows the judge-vs-human gap at the agent level). For us: pure lineage context; text-only; weights-only; judge is fully subjective.

---

## 6. Survey of Self-Evolving Agents — FOUND

**Citation:** Gao et al., "A Survey of Self-Evolving Agents: What, When, How, and Where to Evolve on the Path to Artificial Super Intelligence." arXiv:2507.21046 (Jul 2025). Repo: https://github.com/CharlesQ9/Self-Evolving-Agents (cloned at `code-refs/selfevo-survey`; paper-list only).
Files: `2507.21046.pdf`, source in `src-2507.21046/`.

**Summary.** First systematic survey; organizes by what/when/how/where to evolve. Used here to enumerate the field and answer the two novelty questions.

### Q1: Does ANY published system do DGM/SICA-grade harness/code self-rewriting in the VISUAL domain?
**Answer: No — not as of this search (2026-08-23).** Evidence:
- The survey's own taxonomy places every "rewrites its own operational code" system in text/coding: Darwin Gödel Machine (2505.22954), Gödel Agent, AlphaEvolve, SICA (2504.15228-family, "autonomously edit its own codebase"), ADAS/AFlow/AgentSquare (architecture search over code/workflows). Its GUI/visual section (`where_to_evolve.tex`) lists only weight-, memory-, or skill-level evolution: Navi/WindowsAgentArena failure-replay, WebVoyager self-fine-tuning (30%→59%), ReAP episodic memory, AutoGUI skill mining, MobileUse hierarchical reflection, Mobile-Agent-E Tips/Shortcuts memory, MobileSteward summarized executions, Yuan et al. pixel-grounded self-reinforcement (weights). None rewrites its own harness.
- Independent web sweep found the closest 2026 candidates (all verified, none closes the square):
  - **ComfyClaw** (arXiv 2607.01709, "Self-Evolving Skill Harnesses for Image Generation Workflows"): visual domain, but evolves a *skill library* (components distilled from trajectories/errors/verifier feedback) for ComfyUI workflow construction; verifier is a region-level **VLM judge**; the agent's own orchestration code is fixed. Skill-bank evolution (VisualClaw-class), not harness rewriting; subjective verifier.
  - **SIA** (Hexo Labs, arXiv 2605.27276, github.com/hexo-ai/sia): DOES rewrite the harness (system prompt, tool-dispatch logic, retry policy, answer-extraction code) AND updates LoRA weights, choosing between the two each run — but its domains are legal classification (accuracy), GPU kernels (runtime), and (biological-)data denoising (MSE). No visual perception agent, no rendering loop, no VLM anywhere in the verify path, no verifier-kind ablation. This is the nearest *mechanism* neighbor; it is not in the visual domain.
  - **Red Queen Gödel Machine** (arXiv 2606.26294): co-evolves agents AND their evaluators (agent-as-judge panels; epoch-frozen utilities) — on coding, paper reviewing, proof grading. Relevant to verifier-evolution discussion; not visual.
  - **Agent0-VL** (arXiv 2511.19900, ICML'26): "self-evolving" tool-integrated vision-language reasoning — but evolution = RL weight updates of a Solver/Verifier dual-role LVLM with tool-grounded self-rewards. Weight-space, not harness.
  - **manim-trainer / Silva 2026** (arXiv 2604.18364): SFT + "visually grounded RL" (GRPO/GSPO) for Manim-code LLMs — weight-space with render-derived reward; not self-modifying, not a harness loop.

### Q2: Does ANY use an objective PIXEL-GROUNDED verifier inside a self-improvement loop?
**Answer: Only at the weight level or for single components — never for harness/code self-rewriting of a visual agent.** Closest candidates:
- RLRF-style "RL from Rendering Feedback" for SVG code models and manim-trainer's visually grounded GRPO: render output, compare to target/reward visually, update WEIGHTS.
- Verifier-based RL for image editing (arXiv 2604.27505): weight-space.
- Survey's yuan2025enhancing: pixel-level GUI grounding self-reinforcement — weights.
- SIA's denoising arm optimizes an MSE objective while rewriting its scaffold — an objective scalar in a signal task, but not a rendered-visual-output-vs-procedural-ground-truth verifier for a perception/generation agent, and SIA runs no pixel-vs-judge comparison.
- VisualClawArena's executable checkers: objective, but verify workspace text/file state, not pixels, and the checkers are hand-authored per scenario, not procedurally generated.
- **Directly supporting our ablation motivation:** ManimAgent's measured VLM-judge/human decorrelation (r = -0.17) and "Self-Authored Verification Is Unreliable in Heuristic Self-Improving Agents" (arXiv 2607.24300: "verifier-deployment gap" — self-scores stay near-perfect while deployment performance degrades; their SEAL fix = sealed external audit). Both argue that self-improvement loops need an external objective verifier — which is precisely what a procedural pixel ground truth provides and what no visual-domain system currently uses.

**(f) Open square (cluster-level):** The intersection {outer loop rewrites agent harness code} ∩ {visual domain} ∩ {objective procedural pixel-ground-truth verifier} ∩ {verifier-swap (pixel vs VLM-judge) ablation} is empty in the published record. Every axis is individually occupied: harness rewriting (DGM/SICA/SIA/Gödel Agent — text domains), visual self-evolution (ManimAgent/VisualClaw/ComfyClaw — memory/skills only, VLM-judged or label-gated), pixel-grounded rewards (RLRF/manim-trainer/image-editing RL — weights only), verifier-reliability analysis (ManimAgent, 2607.24300, Red Queen GM — none run pixel-vs-judge in a visual harness loop).

---

## Defensible novelty position (3 sentences)

1. No published system performs DGM/SICA-grade self-rewriting of an agent's harness code in the visual domain: existing visual self-evolvers (ManimAgent, VisualClaw, ComfyClaw, GUI agents in the 2507.21046 survey) evolve only memory entries, text skill cards, or model weights around a hand-fixed harness, while all harness-rewriting systems (DGM, Gödel Agent, SICA, SIA, Red Queen GM) operate on coding/text tasks with label- or runtime-based verifiers.
2. No self-improvement loop of any kind — memory-, weight-, or code-level — has used a procedural pixel-ground-truth verifier over rendered agent output: pixel-grounded rewards appear only in one-shot weight-space RL (RLRF, manim-trainer, image-editing RL), and visual agent loops instead rely on VLM judges that ManimAgent itself measures at near-zero or negative correlation with human judgment (Pearson r = -0.17).
3. Therefore an outer loop that rewrites a visual agent's harness code against a procedural pixel-ground-truth verifier, with a controlled verifier-swap (pixel-metric vs VLM-judge) ablation, occupies an empty and well-motivated intersection — the swap ablation directly quantifies the verifier-deployment gap (arXiv 2607.24300) that the field has documented but never isolated in a visual harness-rewriting loop.

## Design intel worth stealing
- ManimAgent: fixed-probe frozen-snapshot protocol (read-only memory at eval; disjoint build/probe splits; shuffled-content control; matched-budget RAG control) — adopt for our outer-loop evals. Also: report headline metrics from a signal INDEPENDENT of the loop's internal reward (they used humans; we can use held-out pixel metrics).
- Vision-SR1: sufficiency-probe reward pattern (can a downstream pass succeed from the intermediate artifact alone?) — portable to harness-level checks.
- VisualClaw: utility-tracked pruning + dedup to keep evolved-artifact banks "self-healing"; hot/cold injection to bound prompt cost; note their finding that evolution gains shrink on stronger backbones (report per-backbone).
- CSR: attention-mass-on-visual-tokens as a mechanistic metric of whether iterations drift linguistic; λ-weighted grounding term determines drift direction.
- 2607.24300 (SEAL): keep the acceptance verifier sealed/exogenous — our pixel verifier must be unmodifiable by the evolving harness (quarantine the ground-truth generator from the rewrite scope).

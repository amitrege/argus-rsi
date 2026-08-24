# Theory & Collapse Cluster: Generation-Verification Gap + Self-Consuming Loops

Reading notes for the RSI-harness project. Papers in `papers/theory-collapse/` (PDF + TeX source per paper).
Our experiment: recursive self-improvement loop over a visual agent harness; experimental variable = verifier:
**Arm A = objective pixel metrics** (deterministic, ground-truth-adjacent) vs **Arm B = VLM judge** (model-based proxy utility).

Verification status: all 8 papers found and verified against arXiv (PDFs + TeX sources downloaded, content read from source).
One correction to our brief: "Aha Moment Revisited" is June **2025** (arXiv 2506.17417), not 2026.

---

## 1. Mind the Gap: Examining the Self-Improvement Capabilities of Large Language Models

**Citation:** Yuda Song, Hanlin Zhang, Carson Eisenach, Sham M. Kakade, Dean Foster, Udaya Ghai. arXiv:2412.02674 (v2 Feb 2025), ICLR 2025. Amazon / CMU / Harvard.

**Summary.** The core formal framing for our project. Decomposes self-improvement into three modular components: (1) generation of candidate responses, (2) verification via a proxy utility computed by a model, (3) model update by distilling the verifier-reweighted distribution. Defines the generation-verification gap (GV-Gap) as *the* quantity governing whether one round of self-improvement helps. Empirically (Qwen/Llama/Yi families, GSM8K/MATH/NQ/Sudoku, base models, lm-eval-harness + vLLM): a *relative* variant of the gap scales monotonically (~linearly) with log pre-training FLOPs; small models have zero/negative gap; iterative self-improvement saturates in 2–3 rounds with a measurable loss of generation diversity; factual-recall tasks are "unimprovable" (gap ≈ 0 regardless of scale).

### (a) Formal definitions

Setup: prompt space X, response space Y, model class F ⊆ {f: X → Δ(Y)}. A task τ gives prompt distribution μ_τ ∈ Δ(X) and ground-truth utility u_τ: X×Y → [U_min, U_max]. Objective J(f) := E_{x∼μ}[E_{y∼f(·|x)}[u(x,y)]].

- **Proxy utility:** without access to u, verifier model f defines û_f: X×Y → [U_min, U_max] (e.g., prompted 1–10 score: û_f(x,y) = E_{z∼f(·|x,y,prompt)}[z]).
- **Reweighted distribution:** f_t[w(û_{f'})](y|x) ∝ f_t(y|x) · w(û_{f'}(x,y)) with weight function w: R → R_{≥0}.
  - KL-regularized RL update ⇒ w(s) = exp(s/β).
  - Rejection sampling ⇒ w(s) = 1[s ≥ τ] (threshold τ global or a quantile; "top-n / quantile-n filtering").
- **GV-Gap (Def 3.1):** for generator f and verifier g,
  **Gap(f,g) := J(f[w(û_g)]) − J(f)**. Self-improvement gap: Gap(f) := Gap(f,f).
- **Relative GV-Gap (Def 3.2):**
  **Gap_rel(f,g) := E_{x∼μ}[ (E_{y∼f[w(û_g)]}[u] − E_{y∼f}[u]) / (U_max − E_{y∼f}[u]) ]**
  (per-prompt gap normalized by headroom to max utility — this is the quantity that scales with FLOPs; the absolute gap does not).
- **Three conditions for J(f_{t+1}) > J(f_t):**
  1. *Improvable generation* — utility variance across samples (greedy decoding ⇒ nothing to select).
  2. *Informative verification* — Gap(f_t, g) > 0. Guaranteed if w(û_g)(x,·) and u(x,·) are positively correlated under y ∼ f for all x.
  3. *High-fidelity update* — |J(f_{t+1}) − J(f_t[w(û_{f_t})])| ≤ ε_update (distillation error).
  **Composition guarantee: J(f_{t+1}) − J(f_t) ≥ Gap(f_t, g) − ε_update.**
- Caution flagged: sometimes J(f_{t+1}) > J(f_t[w]) purely from format alignment after finetuning — a confound, not capability gain.

### (b) Measurement protocol (adaptable to our loop)

1. Per prompt x: sample **128 responses** y ∼ f(·|x) (temp 0.7, top-p 0.9, 4-shot, max len 512).
2. Sample **1 verification per response** to get û(x,y). Verification mechanisms compared:
   - **MC**: prompt "Correct/Incorrect", use P("Correct") as continuous score;
   - **CoT-Score** (1–10 with justification) and **CoT-Binary**;
   - **Tournament**: single-elimination pairwise comparisons within a batch.
3. Apply w = threshold/quantile filter; **Gap = accuracy of filtered set − accuracy of unfiltered set** (computed against ground-truth u on a benchmark). Gap_rel per Def 3.2.
4. **Cross-verification grid**: fix generator, vary verifier (and vice versa) → Gap(f,g) matrix. Findings: Gap increases with verifier FLOPs (fixed f), decreases with generator FLOPs (fixed g) — stronger generators make errors that are harder to detect.
5. **Iterative loop**: rejection sampling or RL update each round; track (i) generation accuracy, (ii) the gap at each round, (iii) **pass@k for a range of k as the "effective diversity" metric**. Result: gap → ~0 within 2–3 rounds at all model scales; pass@k for small k rises while pass@k for large k *falls* (convergence on wrong answers for some prompts = diversity loss). MC verification collapses (gap ≈ 0) after 1 round; CoT verification survives ~2–3 rounds.
6. Fine-grained verification findings: optimal filter threshold generalizes across model sizes (tune on small, apply to large); different verification mechanisms disagree non-trivially; **simple verification ensembles improve the gap**.

### Key empirical facts to reuse
- Small models (Qwen 0.5B, Llama-2 7B, Pythia, OPT): Gap ≤ 0 for nearly all verification methods despite non-trivial generation accuracy → self-improvement has a capability floor.
- Natural Questions (factual recall): Gap < 1% or negative at all scales → **tasks where verification carries no extra signal over generation are unimprovable**.
- 4×4 Sudoku (verification in P, generation NP-hard): only 72B-class models get a positive gap, but then improvement is huge (50–300% relative) → complexity separation is necessary-ish but not sufficient; the verifier must have been *trained* on verification-like skills.

### (e) Implications for our harness RSI loop
- **Pre-register the GV-Gap as the primary per-iteration diagnostic in both arms**: at each iteration t, compute J on a held-out ground-truth measure for (i) unfiltered generations, (ii) verifier-filtered generations, (iii) the updated harness. Decompose improvement into gap vs update-fidelity vs format confound exactly as they do.
- **Arm B (VLM judge) prediction:** positive gap only if the judge is substantially more capable than the generator on this visual task; gap shrinks as the harness improves (cross-verification result) → diminishing returns built in; expect saturation in ~2–3 iterations.
- **Arm A (pixel metric) prediction:** the "verifier" is not a model, so the gap doesn't shrink with generator strength as long as the metric measures true utility — the loop should saturate only at the metric's ceiling, later than Arm B.
- **Diversity telemetry:** log pass@k / distinct-solution counts every iteration in both arms; theory predicts large-k pass@k decays in Arm B (verifier locks in its own systematic mistakes).
- **Unimprovable-task check:** if pilot Gap ≈ 0 for the VLM judge on our task (e.g., because judging pixel fidelity is as hard as producing it), the VLM arm is predicted flat/negative from the start.
- Use **CoT-style judging with score, not bare MC-probability judging**; consider a small judge ensemble; tune filter threshold on a cheap model and transfer.

---

## 2. Self-Improvement in Language Models: The Sharpening Mechanism

**Citation:** Audrey Huang, Adam Block, Dylan J. Foster, Dhruv Rohatgi, Cyril Zhang, Max Simchowitz, Jordan T. Ash, Akshay Krishnamurthy. arXiv:2412.01951 (Dec 2024), ICLR 2025.

**Summary.** The theory answering "self-improvement cannot create information not already in the model — why would it work?" Answer: because models are often better verifiers than generators, training on self-verified outputs **sharpens** the model — it moves probability mass onto responses the model itself already rates highly. Self-improvement without external information = *amortized inference*: paying training-time compute to make the policy emit its own best-of-N/arg-max response in one sample. Formalizes this, gives a statistical framework (sample-and-evaluate oracle), a coverage-based lower bound, and matching guarantees for SFT-sharpening (best-of-N + SFT) and RLHF-sharpening (KL-regularized RL / DPO-style); online-exploration variants provably help. Empirically validates on Game-of-24 and star-graph planning that best-of-N under the model's own log-likelihood beats greedy/beam.

### (a) Formal definitions and theorems

- **Self-reward:** r_self(y|x; π_base). **Sharpening objective:** train π̂ with π̂(x) ≈ argmax_y r_self(y|x; π_base). Studied instance: **maximum-likelihood sharpening, r_self(y|x) = log π_ref(y|x)** (sharpen toward the sequence-level arg-max response, which is intractable to decode directly; greedy/beam provably fail to find it in general).
- **(ε,δ)-sharpened (Def):** π̂ is (ε,δ)-sharpened relative to π_ref if P_{x∼μ}[π̂(Y*(x)|x) ≥ 1−δ] ≥ 1−ε, where Y*(x) = argmax_y π_ref(y|x).
  - Useful fact: once δ < 1/2 (and arg-max unique), greedy decoding recovers y* — so sharpening to δ < 1/2 suffices.
- **Sample-and-evaluate framework (Def):** algorithm touches π_ref only via (i) sampling y ∼ π_ref(·|x) [generation] and (ii) evaluating likelihood π_ref(y|x) [verification]; complexity m = n·N (prompts × responses).
- **Coverage coefficient: C\* = E_{x∼μ}[1 / π_ref(Y*(x)|x)]** — how much mass the base model already puts on its best responses.
- **Lower bound (Thm):** any sharpening algorithm needs m ≳ C·log|Π| / (ε²·(1+log(C/ε))) — sample complexity of self-improvement is governed by coverage.
- **SFT-Sharpening = amortized Best-of-N:** sample N responses per prompt, keep ŷ = argmax log π_ref, SFT on winners. **Theorem:** with realizability, n = c·log|Π|/(δε) prompts and N* = c·C*/ε samples-per-prompt give an (ε,δ)-sharpened model; total m = O(C*·log(|Π|/δ_fail)·log(1/δ) / (δ ε²)) — minimax optimal for constant δ. Adaptive per-prompt N improves 1/ε² → 1/ε.
- **RLHF-Sharpening:** maximize E_π[r_self] − β·KL(π‖π_ref); exact optimum π*_β(y|x) ∝ π_ref(y|x)·exp(r_self/β) → sharpening as β→0. DPO-style square-loss implementation gets comparable guarantees; online exploration (XPO-style) provably better in some regimes.

### (b) Measurement protocol
- Inference-time skyline: best-of-N under the model's own self-reward (their proposition: N ≥ log(1/δ_fail)/π_ref(Y*(x)|x) suffices to hit the arg-max with prob 1−δ_fail). Empirical recipe: measure task accuracy of {greedy, beam, BoN-self-reward, sharpened-via-SFT model} — the gap between BoN and one-shot sampling estimates how much amortizable headroom exists; the gap between sharpened model and BoN estimates amortization loss.
- Coverage estimation: they note (with Large-Language-Monkeys-style evidence) that pass@N grows with N ⇒ C* is small in practice; estimating π_ref(good response) via pass@N curves is the practical proxy for C*.

### (e) Implications for our harness RSI loop
- **What self-improvement *is* without external signal:** Arm B (VLM judge, especially if judge ≈ generator family) is formally a **sharpening process** — it can only concentrate mass on what the generator+judge system already rates highly. Its ceiling is "the best response the current harness can already sample," reached faster when coverage C* is good. It cannot exceed best-of-N-under-the-judge performance.
- **Arm A is *not* mere sharpening:** a pixel metric injects external information (the reference/target pixels), so it is closer to RL with a ground-truth reward; its ceiling is the metric's validity, not the model's coverage.
- **Coverage predicts loop speed:** before running, estimate pass@N under each verifier (does sampling N harness rollouts contain a high-scoring one?). If pass@N is flat in N, *neither arm* can improve by filtering — a cheap go/no-go pilot.
- **Concrete quantitative guide:** samples-per-iteration should scale like C*/ε; if the target behavior is rare in the current harness (large C*), best-of-N filtering needs many rollouts per task or the update learns noise.
- **Prediction:** Arm B ≈ amortized BoN — expect its per-iteration gain to track the measured (BoN-under-judge − mean) gap and to vanish once the harness emits judge-favorite outputs in one sample (matches Mind-the-Gap's 2–3-round saturation).

---

## 3. Aha Moment Revisited: Are VLMs Truly Capable of Self Verification in Inference-time Scaling?

**Citation:** Mingyuan Wu, Meitang Li, Jingcheng Yang, Jize Jiang, Kaizhuo Yan, Zhaoheng Li, Minjia Zhang, Klara Nahrstedt. arXiv:2506.17417 (June 2025).

**Summary.** Tests whether inference-time scaling techniques that rely on self-verification transfer from LLMs to VLMs, including RL(GRPO)-tuned VLMs advertised for "Aha-moment" self-reflection (R1-VL-2B/7B, VLAA-Thinker-3B/7B, VL-Rethinker-7B, base Qwen2-VL-2B; GeoQA-170K subset of 754 items + MathVista testmini 1000). Findings: (1) generation-weighted **majority voting consistently beats verification-weighted best-of-N with self-verification** (+4.5% steady gain vs BoN's limited gains and up to **−16.7%** for VLAA models, which tend to re-solve instead of judge); (2) "Aha-moment" responses are rare (8.3% of responses) and are *not* more accurate, nor do they recover wrong predictions; (3) **VLMs sometimes verify better with the image removed** — they fail to use visual context during verification and over-rely on text.

### (b) Measurement protocol (directly reusable)
- Compare four decoding regimes on identical prompts: greedy; majority vote over N samples (proxy for *generation* capability); **BoN with self-verification** — model shown all N candidates and asked to pick the best (proxy for *verification* capability); BoN variants **with image+text vs text-only** input to the verifier (ablates whether visual evidence is actually used in judging). Sampling: temp 0.6, top-k 50, top-p 0.9; N ∈ {4, 8}.
- Aha-moment audit: GPT-4o prompt flags backtracking/verification behaviors in the reasoning trace; metrics **P*(Correct | A-ha in selected prediction)** and **P(unselected candidate has A-ha ∧ correct | selected prediction wrong)**.

### (d) What it establishes about weak verification signal
For current (including RL-tuned) VLMs, the verification signal is *weaker* than the generation signal on multimodal reasoning: self-selection underperforms simple consensus, and the visual modality is largely ignored during judging. RL with outcome rewards did not create robust self-verification.

### (e) Implications for our harness RSI loop
- **Direct hit on Arm B:** our VLM judge is exactly the "self-verification in inference-time scaling" operator. Prediction: a single-pass VLM judge choosing/scoring harness outputs will underperform (i) majority/consensus aggregation and possibly (ii) no filtering at all — replicate their majority-vote-vs-BoN control inside our loop before trusting the judge.
- **The image-ablation control is mandatory for us:** run the VLM judge with and without the actual screenshots. If judge scores barely change without pixels, the "VLM-judge arm" is really a *text-plausibility* arm and should be expected to drift from pixel-truth — the sharpest possible failure prediction for Arm B on a *visual* task.
- Prediction for the two arms: on tasks where correctness is visually decidable, **Arm A > Arm B**, because Arm B's judge may not consume the pixels; Arm B may even reward visually wrong but verbally confident outputs.
- If we keep Arm B: prefer consensus-of-judgments (multiple judge samples, majority/mean) over one-shot BoN selection, and audit whether "self-corrective" traces correlate with actual metric gains (their audit says no for VLMs).

---

## 4. The Curse of Recursion: Training on Generated Data Makes Models Forget

**Citation:** Ilia Shumailov, Zakhar Shumaylov, Yiren Zhao, Yarin Gal, Nicolas Papernot, Ross Anderson. arXiv:2305.17493; Nature (2024) as "AI models collapse when trained on recursively generated data".

**Summary.** Defines **model collapse**: a degenerative process where model-generated data pollutes successor training sets, so later generations mis-perceive reality. *Early collapse*: tails of the distribution vanish. *Late collapse*: modes entangle and converge to a low-variance distribution unlike the original. Two error sources: **statistical approximation error** (finite samples; primary — it alone drives collapse) and **functional approximation error** (model expressivity; secondary — one-shot absent statistical error). Theory: discrete distributions → Markov chain absorbs into delta functions; 1-D Gaussian → variance of the generation-n distribution grows like σ²(1+n/M) while the fitted parameters do a random walk, with expected Wasserstein-2 risk lower-bounded by a sum of 1/M_i terms — **finite constant-size sampling per generation guarantees divergence; avoiding it needs superlinearly growing sample counts**. Experiments: GMM and VAE collapse within tens of generations; OPT-125m fine-tuned recursively on wikitext2 degrades in perplexity, with tails first lost then replaced by model-invented junk tails.

### (c) Collapse conditions and detection metrics — precise
- **Data-mixing process:** generation i+1 samples dataset from p_{i+1} = α_i·p_{θ_{i+1}} + β_i·p_i + γ_i·p_0 (fractions of new-model synthetic / previous-generation data / original real data, α+β+γ=1). Pure-loop theory is α=1 (β=γ=0); experiments vary mixes.
- **Gaussian risk formulae:** with per-generation sample sizes M_i, E[R^{n+1}_{W2}] = (3/2)σ²·(1/M_0 + … + 1/M_n) + O(2); Var scales with Σ1/M_i². Generalized (noisy approximator, mild orthogonality assumptions): E[R_W2] ≥ TrΣ·Σ_i 1/M_i + Σ_i E‖ε_i‖².
  ⇒ **Condition for non-divergence: Σ 1/M_i must converge, i.e. M_i must grow superlinearly in generations; any constant-M loop diverges in expectation** (and the only absorbing states are delta functions — total diversity loss).
- **LLM experiment conditions:** OPT-125m, wikitext2, 64-token blocks, 5-way beam search generation of same-size synthetic corpus, each generation fine-tuned *from the original pre-trained checkpoint* (not from the previous generation's weights):
  - **0% original data preserved, 5 epochs:** perplexity degrades from 20 → 28 over generations; long junk tails appear.
  - **10% original data preserved each generation, 10 epochs:** *minor* degradation only — a small fresh/real anchor strongly attenuates (but does not eliminate) collapse.
  - Repetition-penalty control: forcing non-repetitive sampling makes collapse *worse* (biased sampling → lower-scoring continuations → worse successors).
- **Detection metrics used:** (i) task perplexity of each generation on the *original* held-out test set (quality); (ii) **histogram of per-sample perplexities of generation-n outputs as evaluated by the generation-0 model** — collapse signature = mass shifting toward the high-likelihood center (tail loss) *plus* a growing improbable tail (hallucinated junk); (iii) for GMM/VAE: L2 distance to original model, visual mode entanglement, latent-density concentration toward the mean.

### (e) Implications for our harness RSI loop
- Our loop trains/updates the harness on its own verifier-filtered rollouts ⇒ it *is* learning with generational data. **Both arms inherit the statistical-error random walk**; the verifier determines the sampling bias, not whether resampling error exists.
- **Anchor with real data every iteration:** keep a fixed fraction of iteration-0 tasks/demonstrations/reference outputs (their 10% result says even a small anchor massively slows collapse). Never train purely on the latest generation's outputs.
- **Adopt their detector:** hold the iteration-0 harness (or an external reference model / reference pixel corpus) fixed and score every later iteration's outputs under it; watch for (a) concentration toward "safe" high-likelihood outputs, (b) emergence of an improbable-output tail. This works identically in both arms and is verifier-independent.
- **Superlinear-sampling rule of thumb:** if we run many iterations, per-iteration rollout budgets should grow, not stay constant — otherwise drift accumulates as Σ1/M_i even when the verifier is perfect.
- Prediction: **Arm B collapses in the "late" mode** (converges to judge-pleasing house style, low variance), while **Arm A's failure mode is drift orthogonal to the pixel metric** (whatever SSIM/Δ-pixels doesn't measure random-walks freely). Neither metric-passing rate alone will show this — the diversity/tail metrics will.

---

## 5. Self-Consuming Generative Models Go MAD

**Citation:** Sina Alemohammad, Josue Casco-Rodriguez, Lorenzo Luzi, Ahmed Imtiaz Humayun, Hossein Babaei, Daniel LeJeune, Ali Siahkoohi, Richard G. Baraniuk. arXiv:2307.01850 (July 2023), ICLR 2024. (Rice/Stanford.)

**Summary.** Studies **autophagous (self-consuming) loops** where generation t's training data includes samples from previous models, across three regimes and with an explicit **sampling-bias parameter λ** modeling cherry-picking. Defines *Model Autophagy Disorder (MAD)*: E[dist(model_t, P_real)] increases with t. Main results: **fully synthetic loop** → quality (precision) or diversity (recall) necessarily degrades — unbiased sampling (λ=1) loses quality; biased sampling (λ<1) preserves/boosts quality but collapses diversity rapidly; **synthetic-augmentation loop** (fixed real set reused forever) only *delays* MADness; **fresh-data loop** (fraction p of new real data each generation) *prevents* it — performance converges to a limit WD(n_r, n_s, λ) independent of the initial model, and there is a **phase transition**: modest synthetic data can *help* (effective sample size n_e > n_r) but past an admissible threshold it hurts; **more sampling bias (smaller λ) shrinks the admissible synthetic budget**. Experiments: StyleGAN2 + DDPM on FFHQ, DDPM on MNIST, WGAN-GP, GMMs, Gaussians.

### (a)/(c) Formal definitions, collapse conditions, and metrics — precise
- **Autophagous process:** sequence (M^t), each trained from scratch on D^t = (D_r^t, D_s^t) with n_r^t real + n_s^t synthetic samples; M^1 fully real. **MAD process:** E[dist(M^t, P_r)] increasing in t. Claim: under mild conditions autophagy ⇒ MAD.
- **Three loop variants:** *fully synthetic* (D^t = D_s^t only); *synthetic augmentation* (fixed real D_r + synthetic); *fresh data* (new real D_r^t each generation; real fraction p, so n_r = p·n, n_s = (1−p)·n).
- **Sampling bias λ ∈ [0,1]:** unified knob for cherry-picking/truncation/guidance/temperature. λ=1 unbiased; λ→0 sample at modes with zero variance. (Gaussian: sample N(μ_t, λΣ_t); StyleGAN: truncation; DDPM: classifier-free guidance with λ = 1/(1+w).)
- **Gaussian martingale theorem (fully synthetic):** fitting N(μ_t, Σ_t) to n_s samples drawn with bias λ from the previous fit gives E[μ_t|μ_{t−1}] = μ_{t−1} (martingale ⇒ random-walk quality drift) and E[Σ_t|Σ_{t−1}] = λΣ_{t−1} (supermartingale). **Proposition: for any λ ≤ 1, Σ_t → 0 almost surely.** Even *unbiased* loops collapse diversity; bias only accelerates it (and freezes the random walk at a biased point: quality kept, diversity gone). Random-walk step size ∝ 1/√n_s: more samples per generation = slower MADness.
- **Fully synthetic empirical:** λ=1 → FID rises, precision (quality) falls, recall stable-ish; λ<1 → precision maintained/raised while **recall (diversity) crashes rapidly**; FFHQ faces converge to near-identical images; MNIST digits blur/merge.
- **Synthetic augmentation (fixed real set):** all metrics still degrade with t — reusing the same real data delays but does not prevent MAD.
- **Fresh-data loop conditions:** limit point exists and depends only on (n_r, n_s, λ): lim_t E[dist(M^t, P_r)] = WD(n_r, n_s, λ) — initial model forgotten. Define **effective sample size n_e** by E[dist(M(n_e), P_r)] = WD(n_r, n_s, λ) where M(n_e) is trained on n_e real samples only. **Admissible** iff n_e/n_r ≥ 1.
  - There is a **phase transition in n_s**: below a threshold synthetic data *increases* n_e (it launders earlier real data into later generations); above it n_e < n_r.
  - The admissible n_s threshold does **not** scale with n_r (becomes ~constant as n_r grows) — you cannot keep a fixed synthetic:real *ratio* and stay safe at scale.
  - **Smaller λ (more cherry-picking) ⇒ smaller admissible synthetic budget.** As λ→1 unbiased synthetic data appears always-admissible in the Gaussian case (but real pipelines are never unbiased).
- **Metrics for MADness:** **FID** (Wasserstein-2 in Inception feature space) for overall distance; **precision** (fraction of synthetic samples falling within k-NN balls of real data, k=5) for quality; **recall** (fraction of real samples covered by synthetic k-NN balls) for diversity. Track all three per generation; MAD = FID↑ with either precision↓ or recall↓.

### (e) Implications for our harness RSI loop
- **Verifier-filtering = biased sampling.** Selecting top-scoring rollouts is exactly λ<1 cherry-picking. MAD's cleanest prediction for *both* arms: **quality-per-verifier can rise while output diversity collapses**; and the harder we filter, the smaller the amount of self-generated training data we can safely reuse.
- **Arm-differential prediction:** Arm A's bias direction is anchored to ground truth pixels (bias toward true utility ≈ "guidance toward the reference"), so its diversity collapse concentrates on *correct* outputs; Arm B's bias direction is the judge's mode preference — expect convergence to a judge-pleasing house style whose distance from pixel-truth random-walks (precision-under-judge up, precision-under-pixels flat/declining).
- **Run our loop as a fresh-data loop:** inject new real tasks/reference images each iteration; per MAD, that bounds the limit error at WD(n_r, n_s, λ) instead of guaranteeing divergence. Budget guide: the admissible synthetic fraction *shrinks* as we filter harder — if Arm B's judge is very selective, keep its synthetic reuse small.
- **Adopt FID/precision/recall analogues as loop telemetry** (in a visual feature space — even CLIP/DINO features of harness outputs): quality = precision vs reference corpus, diversity = recall vs reference corpus, plus overall FID per iteration, *measured identically in both arms* so verifier-induced mode collapse is visible even when each arm's own reward is rising.
- **Detect Goodhart divergence:** Arm A metric ↑ with FID/recall ↔ flat = healthy; Arm B judge-score ↑ while pixel-precision ↓ = MAD-style drift — the signature experiment outcome our two-arm design can surface.

---

## 6. SELF-[IN]CORRECT: LLMs Struggle with Discriminating Self-Generated Responses

**Citation:** Dongwei Jiang, Jingyu Zhang, Orion Weller, Nathaniel Weir, Benjamin Van Durme, Daniel Khashabi. arXiv:2404.04298; AAAI 2025. (COLM-format source.)

**Summary.** The cleanest *critic* of "verification is easier than generation." Introduces a controlled framework where the same LLM (i) generates n candidates and (ii) discriminates among **the same pre-generated candidates**, so generation can be scored as *random choice* among candidates and discrimination as *model choice* among identical candidates with identical score bounds. Across GSM8K, TriviaQA, TruthfulQA, MT-Bench and many models (LLaMA-2/3 base+chat, GPT-3.5/4-turbo, etc.): in **54/56 experiments the hypothesis "DG-DIFF ≤ 0" is not rejected** (one-sided McNemar / Wilcoxon, α=0.05) — models are *not* reliably better at picking the best of their own outputs than at generating one. Stronger models show larger (sometimes slightly positive) DG-DIFF; more ICL examples and CoT rationales in the discrimination prompt don't change the conclusion; robust to selection/order bias; non-autoregressive-pretrained FLAN-T5/UL2 don't behave differently.

### (a)/(b) Definition and protocol
- Sample n candidates G(x_i) = {g_1..g_n} ∼ P_LM(x_i) at low temperature.
- **Generation score:** S_gen = (1/m)Σ_i f(g_rand(x_i), y_i) — task metric f on a *randomly chosen* candidate (≡ direct generation).
- **Discrimination score:** feed all n candidates back with a discriminative prompt; model picks label "chosen"; S_disc = (1/m)Σ_i f(g_chosen(x_i), y_i).
- **DG-DIFF := S_disc − S_gen.** Null hypothesis (their "SELF-[IN]CORRECT"): DG-DIFF ≤ 0. Because candidates are shared, both phases have identical support and bounds — this is the fair-comparison trick worth copying.
- Note DG-DIFF is a *selection-operator* version of Mind-the-Gap's Gap(f,f) with w = "pick argmax" instead of threshold filtering.

### (d) What the critics establish
Self-discrimination adds ≈ nothing over generation for most models/tasks; the generation-verification gap is **not a free resource** — it appears only for strong models, favorable tasks, and careful verification protocols. Any RSI design that assumes the generator can reliably rank its own outputs is unsupported by default and must demonstrate DG-DIFF > 0 empirically for its own task.

### (e) Implications for our harness RSI loop
- **Mandatory pilot for Arm B:** compute DG-DIFF for our VLM judge on our visual task with shared candidates (random-pick vs judge-pick among the same k rollouts, scored by ground-truth pixels). If DG-DIFF ≤ 0, Arm B is predicted to be a no-op-at-best RSI arm, and any observed gains are confounds (format effects, extra sampling).
- If judge and generator are the same model/family, expect DG-DIFF ≈ 0 (their self-discrimination case). A *stronger, different* VLM as judge is the only configuration their data gives hope for (echoes Mind-the-Gap's cross-verification scaling).
- Their statistical machinery (one-sided McNemar on per-item paired outcomes) is the right significance test for "did the verifier beat random selection" in our loop reports.

---

## 7. Variation in Verification: Understanding Verification Dynamics in Large Language Models

**Citation:** Yefan Zhou, Austin Xu, Yilun Zhou, Janvijay Singh, Jiang Gui, Shafiq Joty. arXiv:2509.17995 (Sept 2025; ICLR-2026-format source). Salesforce AI Research / Dartmouth.

**Summary.** The "gap is conditional" critic. Systematically measures generative verification (CoT judge → Correct/Incorrect verdict) across 3 axes — problem difficulty, generator strength, verifier strength — on 12 benchmarks (math, MMLU-Pro knowledge, NL reasoning), 14 open models (2B–72B) + GPT-4o, every model used as both generator and verifier. Core findings: **(RQ1)** TPR (accepting correct answers) rises as problems get easier, but TNR (catching errors) has *no* consistent relation to difficulty; hard-problem false negatives are largely caused by the verifier *solving the problem itself* wrongly (39.1% of FNs on hard problems contain a wrong verifier-generated reference answer). **(RQ2)** Stronger *generators* make verification harder: TNR drops sharply (e.g., Qwen2.5-72B verifier: TNR 0.68 on Llama-3.1-8B errors → 0.17 on Qwen3-32B errors) because strong generators' errors are internally coherent, while weak generators' errors are surface-detectable. **(RQ3)** Verifier verification accuracy tracks verifier *generation* capability overall (near-linear on medium problems, r > 0.9), but is regime-dependent: flat/plateaued on hard problems (even below-random on hard NL reasoning), threshold effects on easy ones. Application: weak generator + fixed verifier can approach a strong generator's post-verification performance.

### (b) Measurement protocol (precise, reusable)
- **Generation capability:** pass rate p_G(x) = Pr[a(r) = y*(x)], estimated with K=64 samples/problem (temp 0.7); dataset-level p̂_G(D).
- **Problem difficulty:** d(x) = mean pass rate over the *pool of diverse generators* (model-agnostic difficulty) — then quartile/bin stratification.
- **Verifier evaluation:** balanced response sets (4 correct + 4 incorrect per problem where possible, from the 64-sample pools); verifier greedy-decodes CoT + verdict; report **TPR = E[V | correct], TNR = E[1−V | incorrect], balanced accuracy = (TPR+TNR)/2**. Invalid verdicts counted 0.5.
- **Verification-augmented test-time scaling metric:** conditional pass rate of the verifier-retained pool, p̂_{G,V} = mean over problems of (Σ_i 1[correct_i]·V_i) / (Σ_i V_i), falling back to p̂_G if the verifier rejects everything; **verification gain Δp̂_V = p̂_{G,V} − p̂_G.**

### (d) What it establishes about when verification is weaker than generation
Verification is not uniformly easier: the signal degrades exactly where an RSI loop needs it most — on **hard problems** (verifier can't produce a reference to compare against) and against **strong generators** (their mistakes are coherent). So the GV-Gap is an interaction effect: Gap(f, g | difficulty) shrinks along the loop's own trajectory as f strengthens, and TNR (the error-rejection half of the signal) is the first casualty.

### (e) Implications for our harness RSI loop
- **Predicted failure trajectory for Arm B:** early iterations — harness weak, errors sloppy, VLM judge rejects them well (high TNR) → real gains. Late iterations — harness outputs are coherent-but-wrong in subtle visual ways → judge TNR collapses → false positives flood the training set → plateau, then possible regression via training on judge-approved errors. **Arm A's TNR is difficulty- and generator-strength-independent** (a pixel diff doesn't care how plausible the output looks), so Arm A should keep improving after Arm B plateaus. This is the single sharpest discriminating prediction between our arms.
- **Stratify our benchmark by difficulty** (their d(x) via multi-agent pass rates on the task suite) and report per-iteration TPR/TNR of *both* verifiers against ground truth. Expect Arm B's verification gain Δp̂_V to shrink with iteration index; Arm A's to stay ~constant until metric ceiling.
- **Judge choice:** use the strongest available VLM as judge and *don't* co-scale the generator past it; their RQ3 says judge quality buys accuracy mainly on medium-difficulty tasks — seed the task pool there for maximum Arm-B signal.
- Their weak-generator + fixed-verifier result supports a cheap-loop design: a modest harness model + strong fixed verifier may match a stronger harness without verification — worth a cost-frontier note in our writeup.

---

## 8. Large Language Models Cannot Self-Correct Reasoning Yet

**Citation:** Jie Huang, Xinyun Chen, Swaroop Mishra, Huaixiu Steven Zheng, Adams Wei Yu, Xinying Song, Denny Zhou. arXiv:2310.01798; ICLR 2024. (Google DeepMind / UIUC.)

**Summary.** The canonical iterative-refinement-without-ground-truth failure analysis. Distinguishes self-correction **with oracle labels** (ground truth used to decide when to stop) from **intrinsic self-correction** (model alone decides). With oracle labels, reported gains reproduce (GPT-3.5 GSM8K 75.9→84.3, CSQA 75.8→89.7). Remove the oracle and **accuracy drops after "self-correction" on every model × benchmark tested**: GPT-3.5 CSQA 75.8→38.1 (round 1!), GSM8K 75.9→75.1→74.7; GPT-4 GSM8K 95.5→91.5→89.0; Llama-2-70b-chat GSM8K 62.0→43.5→36.5. Mechanism: models mostly can't judge correctness of their own reasoning — they flip correct answers to incorrect more often than the reverse; prompt variations don't rescue it. Also shows multi-agent debate ≤ self-consistency at equal sample counts, and that some published "self-correction" gains come from bad initial prompts (the feedback prompt smuggles in task information).

### (b) Protocol worth copying
Three-step loop: generate → prompt model to critique its own output → prompt to re-answer given the critique; up to 2 rounds; **the oracle vs intrinsic contrast is the experimental design** — identical pipeline, only the stopping signal differs. Answer-change bookkeeping (correct→incorrect vs incorrect→correct transition matrix) is the diagnostic that reveals *why* performance moves.

### (d) What it establishes
External, reliable verification signal is the load-bearing component of "self-"improvement: the same loop is strongly positive with an oracle stop-signal and reliably negative without one. Feedback-prompt confounds can masquerade as self-improvement.

### (e) Implications for our harness RSI loop
- **Arm A ≈ oracle-label regime, Arm B ≈ intrinsic regime** (to the degree the VLM judge shares blind spots with the harness's own VLM). The paper predicts the sign of the arm difference outright: oracle-gated loops gain, self-gated loops lose or stagnate.
- Log the **transition matrix per iteration** (fixed→fixed, broken→fixed, fixed→broken by ground-truth pixels) in both arms; Arm B is predicted to show a growing fixed→broken flow that judge scores don't see.
- Watch the **prompt-confound**: if our VLM judge's feedback text is fed back into the harness, apparent Arm-B gains may come from information in the feedback prompt, not from verification — ablate with content-free feedback ("review your answer") as they do.

---

# Synthesis: predictions for the two-arm harness RSI experiment (hypothesis section input)

**H1 (direction of arm difference).** Pixel-verifier arm (A) improves more and for longer than VLM-judge arm (B). Grounds: oracle-vs-intrinsic contrast (Huang 2310.01798); GV-Gap requires verifier signal exceeding generator, which self/VLM judging often lacks (SELF-[IN]CORRECT 54/56; Aha-Revisited majority>BoN for VLMs).

**H2 (Arm B trajectory shape).** Early real gains (if judge ≫ harness), saturation within ~2–3 iterations, then plateau/regression. Mechanisms: gap shrinks as generator strengthens (Mind-the-Gap cross-verification); judge TNR collapses against a stronger generator's coherent errors (Variation-in-Verification); loop = sharpening toward judge-argmax, bounded by BoN-under-judge skyline (Sharpening).

**H3 (diversity collapse in both arms, worse/different in B).** pass@k (large k) and recall-vs-reference decline over iterations; Arm B converges to a judge-pleasing house style (biased sampling λ<1 ⇒ Σ_t → 0 a.s., MAD), Arm A concentrates on metric-satisfying outputs while unmeasured attributes random-walk (Shumailov statistical error). Detectors: pass@k curves; FID/precision/recall in a visual feature space vs iteration-0 reference corpus; per-sample likelihood histograms under the iteration-0 model (Shumailov's tail signature).

**H4 (Goodhart signature distinguishes arms).** Arm A: pixel metric ↑, ground-truth holdout ↑, FID flat = healthy; failure mode = metric-hacking if pixel metric ≠ true objective. Arm B: judge score ↑ while pixel/holdout accuracy flat or ↓ = MAD drift + false-positive contamination; the image-ablation test (judge scores unchanged without screenshots) predicts this failure in advance (Aha-Revisited).

**H5 (loop hygiene moderates everything).** Injecting fresh real tasks/reference data each iteration bounds the limit error (MAD fresh-loop WD(n_r,n_s,λ); Shumailov 10%-preserved); harder verifier filtering (smaller λ) *reduces* the safe amount of self-generated training data (MAD phase transition — admissible n_s shrinks with bias and does not scale with n_r); constant per-iteration sample budgets accumulate drift as Σ1/M_i (Shumailov).

**H6 (pre-registered go/no-go pilots).** (i) DG-DIFF of the VLM judge on shared candidates scored by pixels — if ≤ 0, Arm B predicted flat; (ii) pass@N under each verifier (coverage) — if flat in N, no filtering-based loop can work (Sharpening C*); (iii) single-round GV-Gap under each verifier — Arm-A gap should exceed Arm-B gap already at iteration 0.

**Instrumentation checklist (union of all measurement protocols).** Per iteration and per arm: J (ground-truth utility) of unfiltered / filtered / post-update harness (Gap and ε_update decomposition); Gap_rel; verifier TPR/TNR/balanced-accuracy vs ground truth, stratified by task difficulty d(x) (multi-generator pass-rate difficulty); verification gain Δp̂_V; pass@k for k ∈ {1..K}; FID + precision + recall vs frozen reference corpus; answer-transition matrix; judge-score-vs-pixel-score correlation (Goodhart monitor); image-ablated judge scores (Arm B only).

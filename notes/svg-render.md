# RENDER-FEEDBACK / SVG GENERATION — cluster notes

Scope: task designs, metrics, difficulty calibration for a self-improvement loop where an inner VLM agent
solves image→SVG reconstruction tasks scored by objective pixel/element metrics.
All papers verified against arXiv sources (PDF + TeX in `papers/svg-render/`, code in `code-refs/`).
Date: 2026-08-23.

---

## 1. RefineSVG — Visual Feedback-Driven Reinforcement Learning for Image-to-SVG Generation
- **Citation**: Liu, Zhou, Zhan. arXiv:2607.27699 (Jul 2026). Code: github.com/liuxiaobo66/RefineSVG (cloned).
- **Brief said** "per-instance closed-loop SVG refinement with visual residuals" — confirmed, that is exactly this paper. It DOES discuss OmniSVG/Chat2SVG/StarVector/RLRF as open-loop ("existing methods remain open-loop at inference time").
- **Summary**: Elevates an MLLM (Qwen2.5-VL 3B/7B) from passive code generator to self-correcting agent. Single-round closed loop: generate SVG → render with CairoSVG → build a multi-dimensional visual residual heatmap (Diff-Map) → feed triplet [target ⊕ render ⊕ diffmap] back with a ReAct prompt → one targeted correction pass. Trained via 3 stages: open-loop SFT (1.52M SVG-Stack pairs, 256×256 canvas), rejection-sampled ReAct cold-start SFT (20K repair pairs), agentic GRPO RL (35K complex samples, G=8 rollouts).

### (a) Task format
Image→SVG reconstruction. 256×256 canvas. Custom 725-token SVG vocabulary: atomic structural tokens (`<path`, ` d="`, `M`,`L`,`C`,`Z`, `/>`), quantized coords (integer token 0–256 + decimal token .00–.99), 256-color palette (128 HSL-sampled + 128 corpus-clustered). Compression: 1977→933 avg tokens (52.8%).

### (b) Metrics (eval): DINO (DINOv2 cosine), CLIP-I2I, SSIM, LPIPS, PSNR, MSE, #tokens.
**Reward (GRPO), exact formulas** (weights w1=0.3, w2=0.5, w3=0.2):
- `R_struct = exp(-3.0 * MSE(I_pred, I_tgt))` (images in [0,1]; exp decay gives fine discrimination near-correct, saturates for bad)
- `R_sem = s * 1[s >= 0.3]`, s = cosine(DINOv2 feats) — hard threshold zeroes badly misaligned outputs
- `R_eff = 0.5*(1 + cos(pi * clamp((r-1.5)/(3.0-1.5), 0, 1)))`, r = pred/gt token ratio (1 below 1.5×, 0 above 3×)
- `R_total`: −0.5 if code missing OR render crash; R_vis − 0.3 if format violation; else R_vis.
**Diff-Map exact implementation** (from code, `SVG_refine_grpo/svg_react_feedback_tool.py`):
YCbCr decomposition; ΔL=|Y_t−Y_p|, ΔC=sqrt(ΔCb²+ΔCr²), ΔG=|gradmag(Y_t)−gradmag(Y_p)| (central differences);
each robust-normalized by its 99th percentile then clipped to [0,1];
`score = (0.25*nL + 0.35*nC + 0.40*nE) ** 0.75`; colorized black→blue→cyan→yellow→red heatmap; 3-panel triptych image.

### (c) Headroom (SVG-Stack-1K, moderate-to-high complexity, trivially simple filtered OUT)
| model | DINO | PSNR | SSIM | LPIPS | MSE |
|---|---|---|---|---|---|
| Qwen3-VL-235B zero-shot | 0.769 | 6.6 | 0.328 | 0.435 | 0.446 |
| GPT-5.2 | 0.925 | 11.9 | 0.611 | 0.280 | 0.123 |
| Gemini-3.1-Pro | 0.914 | 13.2 | 0.656 | 0.241 | 0.121 |
| StarVector-8B | 0.782 | 9.9 | 0.430 | 0.333 | 0.405 |
| OmniSVG-8B | 0.821 | 11.7 | 0.607 | 0.278 | 0.227 |
| RefineSVG-7B | 0.921 | 15.9 | 0.711 | 0.189 | 0.060 |
| LIVE (optimization) | 0.905 | 33.9 | 0.980 | 0.076 | 0.0006 |
Even frontier models sit at SSIM 0.33–0.66 / MSE 0.12–0.45 on medium-hard SVGs → huge headroom. Failure modes named: **geometric drift** (coordinates progressively deviate), **error accumulation** (color/placement errors propagate), **visual hallucination** (redundant/contradictory primitives on occluded & nested structures).

### (d) Refinement loop
- **Single correction round only**; authors say multi-round is open (cold-start supervision for multi-turn is hard). Adaptive stopping = future work.
- Ablation: Diff-Map beats plain rendered-image feedback (7B DINO 0.921 vs 0.902 w/o); gain grows with model scale. Closed-loop beats reward-only RL (Direct RL ≈ RLRF style): 7B DINO 0.921 vs 0.880.
- **Cold-start band-pass filter — key mid-range idea**: keep only drafts whose CLIP similarity to target is in a *moderate band* (drop near-perfect: no learning signal; drop broken: correction degenerates to re-generation) + structural topology-compatibility filter so supervision = local revision not rewrite.

### (e) Rendering stack
CairoSVG (`cairosvg.svg2png`) everywhere (paper footnote + code). White-background compositing of RGBA. Reward code renders both at fixed size. Failure ⇒ hard penalty −0.5.

### (f) For our build
- Diff-Map is cheap (numpy only) and directly reusable; feed triplet not just render.
- exp(−κ·MSE) reward shaping (κ=3) keeps gradient near the top; DINOv2 threshold kills degenerate stubs.
- Token-length cosine-decay penalty prevents RL redundancy stacking.
- Band-pass difficulty filtering (moderate CLIP-sim drafts) = exact recipe for "mid-range initial score" tasks.

---

## 2. IntroSVG — Learning from Rendering Feedback for Text-to-SVG Generation via an Introspective Generator–Critic Framework
- **Citation**: Wang et al., CVPR 2026. arXiv:2603.09312. Code: github.com/gitcat-404/IntroSVG (cloned). Project: gitcat-404.github.io/IntroSVGProject.
- **Brief discrepancy**: it is **text→SVG** (not image→SVG); the "improving GPT-4o/Grok-4 zero-shot" claim is real but is their *generalizability experiment*: applying their generate-critique-refine loop as a pure zero-shot prompting strategy to GPT-4o/Grok-4/GPT-5 improves all of them.
- **Summary**: One unified VLM (Qwen2.5-VL-7B) plays Generator and Critic via prompt switching. SFT on 200K standardized (text, SVG) pairs + 50K critique samples + 50K correction samples (GPT-4o as expert generating JSON {score, critique, suggestions}); then DPO on 50K preference pairs (rules: renderable ≻ non-renderable; higher expert score wins if gap > δ). Inference: generate → render (CairoSVG) → critic outputs JSON → if score < 9.5/10 and iter < 3, build correction prompt T(P0, S_n, C_n) → regenerate.

### (a) Task format
Text→SVG. Standardized data: viewBox "0 0 200 200", absolute commands only, integer coordinates, only M/L/C/A/Z, all shapes converted to paths, fill attribute before d, ≤8000 tokens, no monochrome.

### (b) Metrics
RSR (% renderable by CairoSVG), Avg tokens (Qwen tokenizer), FID (Inception), CLIP-T2I, Aesthetic Score (LAION), HPS (human preference score v1). No pixel-recon metrics (no GT image in T2S).
**Data standardization matters enormously**: mixed/decimal → RSR 68.4%, FID 121.5; absolute+integer → RSR 98.6%, FID 32.2.

### (c) Headroom (their T2S test set)
Zero-shot frontier: GPT-4o FID 37.0 / CLIP 0.275; Grok-4 FID 33.1; Claude 4.5 Sonnet FID 39.7 / best CLIP 0.285 & HPS. IntroSVG-7B: FID 26.2. Base Qwen2.5-VL-7B zero-shot: FID 71.1. Domain models render-fail a lot (OmniSVG RSR 75.4%, SVGen 84.6%).

### (d) Refinement loop — iteration curves (the best public numbers on this)
Own model, N_max=3, threshold 9.5, gen temp 0.5, critique/refine temp 0.0:
FID 29.76 → 28.69 → 27.65 → 26.18; CLIP 0.2480→0.2529; steady ~1 FID/iter, not yet plateaued at 3.
Zero-shot loop on frontier models (3 iters): GPT-4o 37.8→36.3 (small), Grok-4 41.4→32.9 (large), GPT-5 35.9→32.7.
Feedback format: **rendered PNG + structured JSON critique** {score: float 0–10, critique: text, suggestions: 2–4 actionable items; if ≥9 say "no changes needed"} (exact prompt in `code-refs/IntroSVG/api_inference/inference-critic.py`).

### (e) Rendering stack
CairoSVG (RSR defined against it). Nothing exotic.

### (f) For our build
- 3 iterations is a sane default budget; expect monotone but diminishing gains; weaker models gain more from the loop.
- DPO on render-success + score preferences is a cheap alignment stage; "renderable beats non-renderable" is a free preference rule.
- Critique-as-JSON with score + bounded suggestion count is a good feedback container; deterministic (temp 0) critic.

---

## 3. Chat2SVG — Vector Graphics Generation with LLM and Image Diffusion Models
- **Citation**: Wu, Su, Liao. CVPR 2025. arXiv:2411.16602. Code: github.com/kingnobro/Chat2SVG (cloned).
- **Summary**: Hybrid text→SVG pipeline: (1) LLM (claude-3-5-sonnet) writes an SVG *template* from a 3-level expanded prompt (scene→object parts→layout), restricted to primitives (rect, ellipse, line, polyline, polygon, short paths), 512×512 canvas, each element has unique ID + semantic comment; (2) visual rectification: render template, feed image back to VLM to fix misalignment/ordering — **2 iterations suffice**; (3) SDEdit + ControlNet-tile makes a detail-enhanced raster target; SAM masks with IoU-threshold filtering detect newly added decorative parts → added as polygons; (4) dual-stage optimization with DiffVG: latent space of a path VAE (10 cubic Béziers per path; latent inversion by EMD point-matching loss), then control-point optimization with midpoint-split curves.

### (a) Task format
Text→SVG (template) + image-guided SVG optimization (their stage 2-3 is effectively image→SVG fitting). Iterative natural-language editing supported via semantic path IDs + changed-path tracking.

### (b) Metrics & losses
Eval: CLIP-FID vs 52,805 SVGRepo professional SVGs; **Path-FID** (DeepSVG-style AE trained on FIGR-8-SVG; path = mean of command latents; FID over path embeddings) — a path-level regularity metric; CLIP text alignment. Best-of-15 template selection by ImageReward.
Optimization losses: `L = MSE + 5e-4 * curvature + 5e-6 * pathIoU` (latent stage); curvature = mean ||V_j − 2V_{j+1} + V_{j+2}||²; path-IoU keeps masks near initial layout; point stage: MSE + λ3 curvature, λ3 1e-3→5e-5.

### (c) Capability notes
LLMs cannot write geometrically complex paths — hence primitives-only constraint. Pure optimization baselines produce fragmented non-semantic shapes.

### (d) Refinement loop
VLM visual rectification loop over rendered PNG, 2 iterations enough for layout-level fixes (spatial arrangement, missing parts, z-order). Fine geometry fixed by continuous optimization, not by the LLM.

### (e) Rendering
DiffVG differentiable rasterizer for optimization; cairosvg/svglib utilities in repo for previews.

### (f) For our build
- The primitive-constrained template + "LLM fixes layout, optimizer fixes geometry" split shows what VLMs can/can't correct — our loop should score layout/topology separately from precise curve fitting.
- Path-FID idea → element-level metrics beyond pixels; curvature penalty is a useful smoothness knob.

---

## 4. OmniSVG — A Unified Scalable Vector Graphics Generation Model
- **Citation**: Yang et al. arXiv:2504.06263 (2025; v2 Dec 2025). Code: github.com/OmniSVG/OmniSVG (cloned). Dataset MMSVG-2M + MMSVG-Bench.
- **Summary**: Qwen2.5-VL backbone + SVG tokenizer: SVGs simplified with picosvg to 5 atomic commands M/L/C/A/Z (+ F fill-hex command tokens); coordinates merged one-token per point via `<x,y> → x*w + y`; viewBox 200×200; next-token prediction; 3B/8B models. Dataset: 1.1M icons (Iconfont) / 0.5M illustrations (IconScout) / 0.4M anime characters (Freepik) — an explicit complexity ladder.

### (a) Task formats (MMSVG-Bench)
- Text→SVG (150 prompts per subset); Image→SVG (150 GPT-4o-generated vector-style images w/ transparent background as GT); Character-Reference SVG generation (input char image → novel SVG keeping identity).

### (b) Metrics
T2S: FID, Aesthetic, CLIP, HPS. **I2S: DINOScore (DINOv2 cosine), SSIM, LPIPS, MSE.** Cref: GPT-4o judge 1–10. Repo `metrics/` has implementations (compute_ssim_lpips_mse.py, compute_dion.py, compute_clip.py, compute_aesthetic.py, compute_hps.py, compute_fid.py, count_token.py).

### (c) Capability notes
GPT-4o "limited to icon-level outputs, cannot handle detailed illustrations"; DiffVG/LIVE fine on simple icons, artifacts on complex; OmniSVG competitive with vectorizers at ~10× shorter sequences. Per RefineSVG's table OmniSVG-8B still only SSIM 0.61/MSE 0.23 on hard set → headroom.

### (d/e) Open-loop; renders via cairosvg in eval scripts.

### (f) For our build
- picosvg normalization (no groups/transforms, atomic paths) is the right preprocessing to make element-level scoring well-defined.
- Icon → illustration → character is a natural 3-tier difficulty ladder with existing data.

---

## 5. RLRF — Rendering-Aware Reinforcement Learning for Vector Graphics Generation
- **Citation**: Rodriguez et al. (ServiceNow/StarVector authors), NeurIPS 2025. arXiv:2505.20793. **No dedicated code release found** (closest: star-vector repo).
- **Summary**: SVG-SFT (Qwen2.5-VL 3B/7B on 1.7M SVG-Stack pairs, 32k ctx) then GRPO with rendering-based rewards; 20k high-entropy training samples (>500 tokens). Also text→SVG with Qwen3-8B trained ONLY from captions + CLIP/VLM-judge rewards (no SVG supervision). Renderer: CairoSVG.

### (b) Reward formulas (exact)
- Pixel: `R_img = clip(1 − (1/N)·||norm(I_in) − norm(I_pred)||²₂, −1, 1)` where norm = per-image (x−μ)/σ → scale/exposure invariant.
- `L2 Canny`: same on Canny edge maps after 3×3 dilation (1 iter) + Gaussian blur (size 13) → structural alignment.
- Semantic: DreamSim (concat CLIP+OpenCLIP+DINOv2 ViT-B/16 feats, learned proj); `R_sim = 1 − sim ∈ [−1,1]`; DreamSim-Canny variant for shape-only.
- Length: `R_len = 1 − ((1/L_gt)·max(0, L_pred − L_gt/2))²`, clipped [−1,1] (quadratic penalty past half GT length).
- Text→SVG: CLIP text-image cosine + VLM-as-judge (Qwen2.5-VL-72B, tuned prompt).
- Total = weighted sum. **Ablation: all-rewards-combined best** (MSE 4.55, SSIM 88.45, DINO 96.0, LPIPS 10.75 vs SFT baseline 7.48/78.4/92.6/17.4). L2-only lowers MSE but hurts semantics; DreamSim-only hurts MSE.

### RL hyperparameter findings (transferable to any render-feedback loop)
- Sampling temperature 1.0–1.2 critical for rollout diversity; >1.2 diverges.
- Rollouts 8→64: monotone improvement, no saturation at 64.
- **Removing KL penalty improves learning** (conditional SVG distribution already narrow); also cheaper. clip ε=0.4.
- **RL directly on instruction-tuned (non-SFT) checkpoints FAILS** — need SVG fluency first.

### (c) Headroom (SVG-Stack-Hard, 500 curated complex SVGs; MSE/SSIM ×100)
GPT-4o MSE 16.9 / SSIM 66.9 / DINO 89.0; Claude 3.7 Sonnet 17.7/69.3/79.8; Gemini-2.0-Flash 19.3/60.2/86.5; Qwen2.5VL-72B 23.2/55.7/81.7. RLRF-7B: 1.03/95.1/98.7. VTracer 4.25/87.9 (but −12.9k code-efficiency). → zero-shot frontier ≈ SSIM 0.55–0.69 on hard set = the mid-range band we want.
Failure modes: precise Bézier curves (falls back to basic primitives), spatial layout, fine detail; StarVector loops/hallucinates on long SVGs.
**SVG-Stack-Hard curation recipe** (difficulty calibration): drop broken/white/low-color-entropy; keep ≥500 tokens; cluster by DINO features; stratified-sample 600; manual pass.

### (f) For our build
- Standardized-L2 reward (mean/var normalization) avoids background-dominance failure of raw MSE.
- Canny-edge channel isolates geometry from color — good orthogonal axis.
- Code-efficiency metric: negated mean token-count difference vs GT ("near zero is ideal").

---

## 6. StarVector — Generating Scalable Vector Graphics Code from Images and Text
- **Citation**: Rodriguez et al., CVPR 2025. arXiv:2312.11556. Code: github.com/joanrod/star-vector (cloned). SVG-Bench + SVG-Stack (2.1M).
- **Summary**: image encoder (CLIP ViT) + StarCoder LLM; 1B/8B. Tasks: Image→SVG (SVG-Fonts / SVG-Emoji / SVG-Icons / SVG-Stack, increasing complexity), Text→SVG, Diagram generation. Uses full SVG primitive vocabulary (text, circle, polygon, gradients) rather than path-only.

### (b) Metrics + validity findings (important)
MSE, SSIM, LPIPS, **DinoScore** (introduced here), token length (StarCoder tokenizer). Code (`starvector/metrics/`): DinoScore = facebook/dinov2-base, **mean-pooled last_hidden_state**, cosine sim rescaled `(cos+1)/2`. Also masked-L2 option, FID, FID-CLIP, CLIPScore.
**Pixel-metric pathologies (documented)**: (a) constant backgrounds let near-empty SVGs score decently on MSE/SSIM; (b) oversensitivity to small spatial misalignment (their 'planet' example: visually best output, bad MSE); (c) corner artifacts invisible to MSE. **Human eval preferred StarVector while MSE preferred LIVE → DinoScore correlates with human judgment, pixel metrics can anti-correlate.** LIVE wins MSE with ~18k-token dense soups.

### (d/e) Generation/rendering gotchas
CairoSVG rasterization: `rasterize_svg(svg, resolution=224, dpi=128, scale=2, background_color='white')`; broken SVG → BeautifulSoup XML repair (`clean_svg`) with SIGALRM timeout (cairosvg can hang!); incomplete generations post-processed by cairosvg → 100% compilable (85% compile natively). Inference knobs: temperature, length penalty, logit bias on `<svg-end>`; best-of-k reranked by DinoScore.

### (f) For our build
- Use their 4-dataset complexity ladder naming (fonts < emoji < icons < stack) as canonical difficulty tiers.
- Never score with raw MSE alone; pair with DINO cosine + report token budget.

---

## 7. SVGenius — Benchmarking LLMs in SVG Understanding, Editing and Generation (benchmark pick #1)
- **Citation**: Chen et al. arXiv:2506.03139 (2025). Code+data: github.com/ZJU-REAL/SVGenius (cloned).
- **Summary**: 927 curated real SVGs (Iconfont, 24 domains) → 300-sample benchmark stratified Easy/Medium/Hard; 8 tasks in 3 dimensions (Understanding: PQA/SQA; Editing: bug-fix, code-optimization, style-edit; Generation: text→SVG, image→SVG, style transfer); 22 models evaluated, 3 runs each.

### Difficulty stratification (directly reusable knob set)
Instance metrics per level (means):
| Level | Paths | Commands | Points | ComplexCmds | Cmd/Path | KB |
|---|---|---|---|---|---|---|
| Easy | 2.14 | 35.8 | 132.7 | 12.0 | 21.4 | 0.96 |
| Medium | 9.87 | 150.9 | 739.6 | 56.0 | 27.7 | 4.83 |
| Hard | 16.02 | 228.9 | 1148.7 | 79.9 | 32.6 | 7.63 |
Command complexity weights: M/L/Z=1, Q/T=2–3, C/S=3–4, A=5; plus command-type entropy, coordinate-precision entropy, curvature complexity; PCA-fused score; tertile split (ANOVA p<0.001).

### PSS metric (element-level; their novel contribution)
PSS = 0.6·macro + 0.4·micro. Macro: global shape IoU. Micro: after center/scale normalization, per-path similarity matrix = 0.4·path-IoU + 0.2·color-sim (HSV, saturation-weighted hue: 0.6·h_w·Δh + 0.2·Δs + 0.2·Δv; grayscale → 0.1/0.1/0.8) + 0.4·position-sim (0.6·center-dist + 0.4·size-sim on normalized bboxes); **Hungarian optimal path matching**; plus path-count consistency and path-order (z-stacking) scores. Implementation: `code-refs/SVGenius/src/metrics/pss/`.

### (c) Headroom — Image→SVG results (×10⁻²)
| | Easy SSIM/DINO/PSS | Hard SSIM/DINO/PSS |
|---|---|---|
| GPT-4o | 52.4 / 87.5 / 23.4 | 50.7 / 81.4 / 11.7 |
| Claude-3.7 | 54.0 / 89.9 / 23.7 | 51.2 / 85.5 / 15.5 |
| Gemini-2.0-Flash | 50.1 / 85.2 / 19.8 | 48.3 / 80.2 / 7.3 |
| Qwen2.5-VL-72B | 46.8 / 79.8 / 17.6 | 42.7 / 75.9 / 11.6 |
| StarVector-8B | 37.6 / 74.0 / – | 56.5 / 65.8 / – |
**Even on Easy (≈2 paths) frontier models only reach PSS ≈ 23/100 and SSIM ≈ 0.52** — image→SVG is mid-range difficulty almost out of the box. PQA drops 82.7%→42.2% (GPT-4o) Easy→Hard. Generation degrades gentler (5–10% PSS) than understanding. Failure progression by scale: <7B syntax errors → 7–30B local-vs-global semantics → large models fail style abstraction. Multimodal input adds +5–10 PSS over text-only.

### (f) For our build
Adopt their complexity scorer wholesale (weighted commands + entropy + curvature, PCA) as OUR difficulty knob; adopt PSS as the element-level metric complement to pixel metrics.

---

## 8. (context) Other benchmarks screened, not downloaded
- **VGBench** (2407.10972, EMNLP'24): VGQA + VGen over SVG/TikZ/Graphviz; CLIP-based eval; superseded for our purpose by SVGenius.
- **SVGEditBench / V2** (2404.13710 / 2502.19453): instruction-based SVG *editing* with MSE + compression-ratio metrics; relevant only if we add an edit-task track.
- **SGP-Bench** (2408.08313): symbolic-program *understanding* QA, not reconstruction.
- **VectorGym** (2603.29852): newer multitask suite; noted for future.
- StarVector's **SVG-Bench** + OmniSVG's **MMSVG-Bench** already covered above (#4, #6). Picks: **SVGenius + SVG-Bench(SVG-Stack-Hard recipe)**.

---

## Real (non-synthetic) asset sources for task track

| source | repo | license | scale | complexity (measured) |
|---|---|---|---|---|
| **Twemoji** | github.com/jdecked/twemoji (maintained fork of twitter/twemoji, both ~841MB repos — fetched 127 files instead of cloning) | **code MIT, graphics CC-BY 4.0** (attribution: README mention suffices) | ~3,700 emoji | viewBox 0 0 36 36; elements 1–22 (median 5, p90 11); path-commands median 36, p90 85; flat multicolor fills, **no gradients**; ideal mid-range |
| **flag-icons** | github.com/lipis/flag-icons (17MB → **cloned**, `code-refs/flag-icons`) | **MIT** | 271 countries × (4x3 + 1x1) | bimodal: 55% ≤5 elements (tricolors), 27% 6–30, 18% >30 up to 671 (crests: bo=671, es=542, mx=371); median 5 elements / 804 B, p90 85 elements / 23KB |
| **simple-icons** | github.com/simple-icons/simple-icons (69MB; fetched 36 files) | **CC0-1.0** (brand-trademark caveats for use, fine for research) | ~3,300 brand icons | always **exactly 1 path**, monochrome, 24×24; commands median 21, p90 72; pure curve-tracing difficulty, zero color/layout difficulty |

**Fetched assets**: `code-refs/real-svg-assets/` — `twemoji/` (127 SVGs across smileys/animals/food/vehicles/objects/nature), `simple-icons/` (36), `flags/` (35 curated across the difficulty spectrum). Full flag set in `code-refs/flag-icons/flags/{4x3,1x1}/`.

**Choice: Twemoji as the primary real-task track** — flat colors render identically in cairosvg/resvg (no gradient/filter divergence), 5-element median = mid-range for frontier models (per SVGenius Easy≈2-path data, frontier ≈ PSS 23 there), huge variety, permissive license. Flags give a graded ladder within one visual domain (tricolor → crest); simple-icons give a pure-geometry easy tier. Preprocess everything with **picosvg** (like OmniSVG) to atomic paths for element-level scoring.

---

## RECOMMENDED METRIC SUITE (for a loop needing MID-RANGE initial scores)

Score every rollout on 4 orthogonal axes (all objective, all cheap except DINO):
1. **Pixel**: standardized-L2 reward `clip(1 − mean((z(I_t)−z(I_p))²), −1, 1)` (RLRF) **or** `exp(−3·MSE)` (RefineSVG) — never raw MSE alone (StarVector pathologies: background dominance, misalignment oversensitivity). Report SSIM for humans.
2. **Structure/geometry**: L2 or IoU on **Canny edge maps** (dilate 3×3, blur 13) — separates shape from color.
3. **Semantic**: DINOv2-base cosine on mean-pooled patch tokens, rescaled (cos+1)/2 (StarVector impl); threshold ≥0.3 as validity gate (RefineSVG). Best human-judgment correlate. (DreamSim if budget allows.)
4. **Element-level**: SVGenius **PSS** (Hungarian path matching: 0.4 shape-IoU + 0.2 HSV-color + 0.4 position; + count & z-order consistency). Gives partial credit for "right elements, wrong curves" — precisely the mid-range signal pixel metrics miss.
Plus guards: render-success (hard penalty −0.5 on crash), token-length ratio penalty (cosine decay past 1.5×GT, zero at 3×), format-violation penalty (−0.3).
Composite suggestion (RefineSVG-validated weights): 0.3·pixel + 0.5·semantic + 0.2·efficiency; add PSS as a separate reported metric (and curriculum key), edges folded into pixel term if desired. RLRF ablation says combine all: single-axis rewards get gamed.

## RECOMMENDED DIFFICULTY KNOBS
- **Path count** (dominant): 1–3 easy / 5–12 mid / 15+ hard (SVGenius tiers: 2.14/9.87/16.0).
- **Command mix**: L-only → C cubic → A arcs (weights 1/3–4/5); % complex commands (12→56→80 across tiers).
- **Control-point count** (133/740/1149) and commands-per-path (21/28/33).
- **Color**: monochrome → ≤4 flat fills → many fills (defer gradients — even StarVector rarely nails them; cairosvg/resvg divergence risk).
- **Structure**: occlusion/nesting/z-order (RefineSVG's hallucination trigger), symmetry, counting repeated elements (VLMs fail counting + precise Béziers + global layout first).
- **Canvas/coords**: 200×200 or 256×256 viewBox, **integer coordinates, absolute commands only, M/L/C/A/Z** (IntroSVG: this alone moves RSR 68→99% — do it or easy tasks are artificially hard for the wrong reason).
- **Token length of GT**: ≥500-token SVGs = "hard" (RLRF SVG-Stack-Hard); RefineSVG's RL pool: >700 tokens.
- **Per-instance banding**: pre-score tasks with the baseline model, keep those in the moderate similarity band (RefineSVG cold-start band-pass) → guarantees headroom to climb.
- Loop design: 1 correction round with target+render+Diff-Map triplet (RefineSVG: Diff-Map > plain render); up to 3 rounds with JSON critique {score, critique, ≤4 suggestions} and threshold/max-iter stop (IntroSVG: monotone gains through 3).
- Renderer: **CairoSVG** (used by all 7 papers), white background, fixed output size (224 or 256), with XML-repair fallback + hang timeout (StarVector `clean_svg`/SIGALRM). Consider resvg only for speed; verify parity on flat-color assets first.

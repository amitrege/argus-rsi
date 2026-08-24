# ARGUS — presentation script (ladder form)
*Audience: smart non-researchers. ~6-8 minutes. Each rung: the obvious move → what we did → why. Demo page carries the visuals in the same order.*

**Cold open (15s).** "Coding agents have learned to rewrite their own scaffolding. Vision agents never have — their wrappers are hand-written and frozen. We built the missing thing: a vision agent whose harness evolves. And then we used it to ask a question that matters way beyond pictures: what happens to self-improvement when the thing that says 'better' is also an AI?"

**THE TASK (30s — do not skip this beat).** "Show the agent a picture; it must write code that redraws that picture; we run the code and compare the two images. Why redrawing? Because it's the purest *checkable* test of seeing — you can only redraw what you actually perceived. Every miscount, every drifted position, every wrong color becomes visible and measurable. Think of an optometrist's eye chart: it's 'artificial' *on purpose* — that's what makes eyesight measurable. Our generated scenes are the eye chart — we built them, so we know exactly what's in them; the score can't be gamed and can't have been memorized from training data. Then real emoji and flag artwork keep it honest on real material, and recolored trap images — a *green* pizza — ask whether it sees what's there or what it expects. And picture-to-code isn't a toy: screenshot-to-UI-code, chart-to-data, logo vectorization are products people pay for today."

---

**RUNG 0 — Just a VLM.**
Obvious: give a vision model a picture: "write code that redraws this."
We did exactly that — it's the baseline.
Why show it: it fails in a way everyone can *see*. The drawing feels right and is wrong — wrong counts, drifted positions, muddy colors. **Intuition:** a VLM looks at an image the way you describe your kitchen from memory: "a bowl of fruit on the counter" — never "eleven triangles, one at (28, 45)." It's a describer, not a measurer.
*Show: target vs one-shot attempt.*

**RUNG 1 — Let it look at its own work.**
Obvious: nobody draws in one stroke. Render its code, put it next to the target: "fix the differences."
We did. It helps… then stalls — on our first probe the "fix" made it *worse*.
Why: it's grading its own homework **with the same eyes that made the error**. If your eyes can't see the mistake, looking twice doesn't help.

**RUNG 2 — A referee that can't be sweet-talked.**
Obvious (today): ask another AI to score it. That's what nearly everyone building agents does.
We did NOT — yet. We chose math: because *we* render the image, we can *measure* — count shapes, compare every color, overlap silhouettes. A score with no opinions.
Why: an AI referee has the same kind of eyes that made the errors. The visual world is the one place the environment hands you a referee made of arithmetic — take it. **"But park the AI-judge idea. It comes back at the end, and it's the whole point."**

**RUNG 3 — The strategy is the ceiling now.**
Obvious: scores plateau → a human engineer opens the failures, stares, redesigns the workflow.
We automated the engineer: a second AI reads the agent's work traces — *looking at the actual images* — diagnoses the pattern, and **rewrites the agent's program**. Generations are archived; survival = referee score on held-out tasks.
Why: the model wasn't the bottleneck; the frozen procedure was. This is where "a VLM with a script" becomes "a system that improves how it improves."

**RUNG 4 — A workshop, not a thesaurus.**
Obvious: let the engineer tune prompts. Cheap, safe.
We went further: it can write real code and *manufacture its own pictures to look at* — crops, overlays, difference maps.
Why: prompt-tuning caps at rewording; instruments change what's possible. **And on generation one it proved it** — it decided the vision model should stop *guessing* geometry that can be *measured*, and wrote itself a measuring instrument: real computer vision from scratch, deriving the shape-classification math in a code comment, demoting the VLM from artist to inspector.
*Show: the triptych; then the code excerpt; then the chips: 0.75→0.98 · 4→0 VLM calls · 112s→2.6s.*
*(Pause here. This is the capability beat. "No human wrote or edited a line of this.")*

**RUNG 5 — Keep evolution honest (one breath).**
Obvious: tell it the rules in its instructions.
We didn't trust that: budgets live in code it can't edit; the answer key and the referee's internals sit behind file permissions neither the agent nor its engineer can read; every self-edit is an archived diff.
Why: self-improving systems quietly edit away inconvenient rules. Locks beat promises — and the archive is why we can show its code at all.

**RUNG 6 — Swap the referee. (The experiment.)**
Obvious: back to rung 2 — in the real world most tasks have *no* math referee. No renderer, no answer key. So the industry uses AI judges, and hopes.
We ran the **identical** loop twice: same engineer, same tasks, same budgets. Arm A's "better" is arithmetic. Arm B's is a top-tier AI judge built as carefully as we know how. And secretly, we graded both arms with the math the entire time.
Why: it turns a demo into an answer. If judge-driven self-improvement is real, the hidden truth line climbs with the judge's score. If it's learned flattery, the lines split.
*Show: the 9/10-vs-49.5 exhibit → the referee shoot-out tiles → the two curves.*

**Close (10s).** "A self-improving AI is only as good as the thing that tells it 'better.' You've just watched that sentence be true — in pictures."

---

## Q&A ammo
- **"Did it build that tool once and you cherry-picked it?"** No — 3 for 3. Three fully independent improver runs (different contexts, different failure traces: a pre-launch dry run, Arm A's first generation, Arm B's first generation) all converged on the same move: measure, don't glance — programmatic pixel analysis via connected components. Variations each added something: one invented difference heatmaps it shows the vision model; one noticed a network blip had turned a decent drawing into a zero score and wrapped every step fail-soft — hardened its own infrastructure, unprompted. Building instruments is the system's modal behavior in this domain. (Honest footnote: the 0.75→0.98/2.6s numbers on the exhibit are from one illustrative task; suite-level means are in the ladder chart and generation table.)
- **"Isn't this just coding-agent evolution ported to another kind of coding? SVG is code."** Three answers, escalating. (1) *What evolves is how to see, not how to write.* Coding agents' self-edits discover software-process hygiene — file viewers, retry logic. Ours discovered, on day one, "stop asking the vision model to guess geometry — measure it," and built the instrument. The failures are perceptual; the winning edits are strategies of looking. SVG is the pen, not the point — dictation tests your hearing, not your handwriting. (2) *This loop crosses modalities every cycle* — code→pixels→judgment→language→code. What's optimized is the translation between seeing and doing, the exact seam where models hallucinate. A coding loop can't exhibit "the harness learned to stop trusting the model's eyes" — there are no eyes. (3) *The headline was never "evolution on a new domain" — it's the referee experiment,* which no one has run in ANY domain including coding: same loop, grounded referee vs AI judge, truth logged secretly in both arms. Vision is the one domain where that experiment can be run honestly (renderer = incorruptible referee, free) and where the answer is visible as pictures. If they push "every 'X for domain Y' claims that" — sure, and the test is whether the domain changes the phenomenon. Here: different failure modes, different discovered improvements, different physics of honesty. It does.
- **"With loops and retries, isn't improvement automatic?"** No, measured three ways. The seed harness already loops (describe, draw, look at its own render, revise twice) and its geometry still drifts; our first probe showed a revision making the drawing worse. Six independent shots per task in the pilot: random pick 61.0, judge pick 60.9, so extra shots capture nothing unless the selector is good; the grounded referee captured the full 5.3-point headroom. And the evolved harness wins at identical enforced budgets, its best trick using zero VLM calls. Better procedure, not more attempts.
- **"Does the measuring tool only work because the images are synthetic?"** Its sweet spot is structured graphics, flat shapes, icons, diagrams, and that is the honest scope. On real emoji artwork it helps selectively (hamster 0.55 to 0.66) and struggles elsewhere (the avocado), which the archive prices in via held-out scores. Picture-to-code is the structured-graphics business anyway, UI screenshots, charts, logos. Photos were never the claim.
- **"Isn't the task artificial?"** The generated scenes are artificial *the way an eye chart is* — designed so the capability is exactly measurable and non-memorizable. The suite also contains real assets (emoji, flags) and adversarial re-colorings. And the task family is a real product category (screenshot→UI, chart→data, vectorization).
- "Isn't the CV harness overfitting to simple shapes?" — It kept the VLM path as its own fallback for images its CV can't parse (its decision, in its code); real emoji tasks stay in the mix and keep the ceiling honest.
- "Is the judge a strawman?" — It's built to the strongest published recipe: sees target+attempt side by side, rubric, must explain before scoring, told to ignore beauty, hard caps on structural defects. It still inflates.
- "Could the agent cheat the math referee?" — The score comes from re-rendering its code — the only way to score high is for the drawing to actually match. Components (counts, colors, edges, silhouettes) are all auditable.
- "Why small models inside?" — The drawer is deliberately modest (haiku) so improvement has headroom; the engineer and judge are a tier up (sonnet). Self-evolution gains shrink as the inner model gets stronger — a known effect; our design exploits it.
- "What would this look like beyond pictures?" — Anywhere with a simulator/executor (render, compile, run tests) you can have an arithmetic referee; anywhere without one, you're in Arm B — which is exactly why the divergence matters.

## What was ours vs. adopted (internal honesty — not for slides)
**Adopted, plain-language:** agents rewriting their own scaffold (coding-agent lineage); generation archive + survival-by-held-out-score; engineer reads raw traces not summaries; one improvement per generation; budgets enforced in the executor because prompt rules get edited away; compile→smoke→full validation ladder; judge best practices; image→SVG render-feedback as a task family.
**Ours:** harness self-evolution in the visual domain at all; the verifier-swap experiment with hidden truth logged in both arms (exists in no field); the renderer-as-free-referee framing that makes vision *the* domain where this is possible; the workshop primitives (self-authored CV code + self-made diagnostic images) that turned evolution from prompt-fiddling into instrument-building; green-pizza prior-traps; permission-walled answer key.

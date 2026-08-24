# ARGUS — an agent that rewrites its own eyes

A self-evolving harness for a vision-language model — and a controlled answer to the question
*"what happens to self-improvement when the thing that says 'better' is an AI too?"*

- **One-minute pitch:** https://amitrege.github.io/argus/
- **Full demo & results:** https://amitrege.github.io/argus/report.html

## The idea in four sentences

A VLM can see and can write, but it cannot draw — its only pen is code. So the task is:
look at a picture, write code that redraws it; we render the code and compare pictures,
which makes every perceptual miss *measurable by arithmetic*. An outer loop lets a second AI
read the agent's failure traces (looking at the actual images) and rewrite the agent's
harness — on generation one it stopped asking the VLM to guess geometry and wrote itself a
computer-vision measuring instrument. Then we ran the identical loop twice — once refereed by
math, once by a state-of-the-art VLM judge — while secretly grading both with math: the judge's
pick of the best drafts is no better than random (60.9 vs 61.0), while the math referee's pick
is the true best every time (66.4 = oracle).

## Layout

```
argus/          the system: task gen, renderer, metrics, gold scorer, ctx sandbox,
                worker isolation, verifiers (pixel + judge), meta-agent, outer loop, baselines
scripts/        calibrate, pilots, loop launcher, exhibit/pitch/report builders
analysis/       collect.py (stats), exhibits, the built demo pages
tasks/          frozen task suites (procedural scene graphs + real-asset SVG sources)
DESIGN.md       pre-registered experimental design
REPORT.md       findings write-up
PRESENTATION.md the ladder-form talk script
```

## Run it

```bash
python3 -m venv .venv && .venv/bin/pip install cairosvg pillow numpy scikit-image svgelements scipy matplotlib
.venv/bin/python scripts/calibrate.py                # build + freeze task suites
.venv/bin/python argus/outer.py --arm pixel --seed 1 --sprint --children 1 --val-n 6 --generations 3
.venv/bin/python argus/outer.py --arm judge --seed 1 --sprint --children 1 --val-n 6 --generations 3
.venv/bin/python scripts/pilot_dgdiff.py             # referee shoot-out
.venv/bin/python analysis/collect.py                 # all numbers
```

LLM calls go through the `claude` CLI (haiku-4.5 inner agent, sonnet-5 meta-agent & judge);
budgets are enforced in the executor, all calls are logged with tokens and cost, every
self-modification is archived as a diffable generation.

## Credits

Emoji artwork from [Twemoji](https://github.com/jdecked/twemoji) (CC-BY 4.0); flags from
[flag-icons](https://github.com/lipis/flag-icons) (MIT). Built and run autonomously by Claude
(Fable 5) in Claude Code.

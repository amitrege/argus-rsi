"""Meta-agent: reads the parent harness + its raw execution traces (including
images, via filesystem tools — Meta-Harness 'traces >> summaries'), diagnoses,
and writes a full replacement harness. Same template in both arms; only the
grey-box verifier description differs (STOP lesson: never reveal instances)."""
from __future__ import annotations

import json
from pathlib import Path

from .llm import call_llm
from .ctx import API_CONTRACT_DOC

META_MODEL = "claude-sonnet-5"

VERIFIER_DESC = {
    "pixel": (
        "The verifier is OBJECTIVE and PROGRAMMATIC: it renders the returned SVG "
        "and compares it to the target image with image-processing metrics "
        "(element-level matching of position/size/color, structural similarity, "
        "color agreement, edge alignment, silhouette overlap), yielding a score "
        "in [0,1]. ctx.feedback() returns this exact score plus a factual textual "
        "diff. An SVG that fails to render scores 0."
    ),
    "judge": (
        "The verifier is a fixed vision-language-model JUDGE: it looks at the "
        "target image and the rendered candidate side by side and scores "
        "faithfulness 0-10 (returned normalized to [0,1]) with a written "
        "critique, following a rubric over content, layout, color, detail, and "
        "integrity. ctx.feedback() returns the judge's score and critique. An "
        "SVG that fails to render scores 0."
    ),
}

META_SYSTEM = (
    "You are an expert AI-systems researcher evolving the harness (agent "
    "program) of a small visual coding agent. You diagnose failures from raw "
    "execution traces — including looking at the actual images — and then "
    "rewrite the harness to score higher. You have the Read tool: USE IT to "
    "open trace files and images (paths are given in the prompt) before "
    "deciding anything."
)

META_SCHEMA = {
    "type": "object",
    "properties": {
        "trace_observations": {"type": "string"},
        "diagnosis": {"type": "string"},
        "improvement_title": {"type": "string"},
        "code": {"type": "string"},
    },
    "required": ["trace_observations", "diagnosis", "improvement_title", "code"],
}

CONSTRAINTS = """CONSTRAINTS on the harness file you write:
- A single self-contained Python file defining `solve(task, ctx)` that returns an SVG string.
- Allowed imports: re, json, math, random, statistics, colorsys, itertools, collections, numpy, PIL (via ctx.load_image / ctx.save_image for image IO). NOTHING else — no file IO (no open()), no subprocess, no network, no os/sys/shutil.
- The model behind ctx.llm is a small fast vision model (claude-haiku-4-5): it can look at images you pass by path and follows clear, concrete instructions; long rambling prompts and vague asks hurt it.
- Budgets per task (hard, enforced): 6 ctx.llm calls, 3 ctx.feedback calls, 20 renders/images, $0.50. BudgetExceeded is raised beyond that — structure the code so a valid SVG is always returned before budgets can run out, and wrap risky loops so you can fall back to the best candidate so far.
- The target canvas is 256x256. Tasks are image->SVG reproduction; task["target_png"] is the target image path; task["instruction"] states the format rules (no <text>, no external refs, no gradients/filters).
- Keep total wall-clock modest: every llm call costs 10-60s."""


def build_meta_prompt(arm: str, parent_src: str, parent_label: str,
                      fitness_line: str, worst_lines: list[str],
                      archive_lines: list[str], train_dir: Path) -> str:
    return f"""GOAL: rewrite the visual agent's harness so it scores higher under the verifier, on held-out tasks of the same distribution, at the SAME per-task budget.

VERIFIER (fixed, external — you cannot modify or inspect it):
{VERIFIER_DESC[arm]}

HARNESS API CONTRACT (fixed):
{API_CONTRACT_DOC}

{CONSTRAINTS}

CURRENT PARENT HARNESS ({parent_label}):
```python
{parent_src}
```

PARENT PERFORMANCE:
{fitness_line}
Lowest-scoring recent tasks (raw traces on disk — READ these, including the PNG images, to see what actually went wrong):
{chr(10).join(worst_lines)}
Each task directory contains: task.json, result.json (verifier score + critique), events.json (what the harness did), target.png (the target), final.png (the final render), render_XX.png (intermediate renders), llm_calls.jsonl. View target.png vs final.png pairs with the Read tool.

ARCHIVE HISTORY (what was tried before, avoid repeating failed directions):
{chr(10).join(archive_lines) if archive_lines else "(first generation)"}

PROCEDURE:
1. Open 3-5 low-scoring trace directories under {train_dir} and LOOK at the target vs final-render image pairs. Note concrete visual failure modes (wrong counts? wrong colors? wrong positions? missing detail? render errors?). Budget your reading: images are large — do NOT open more than ~10 image files total, and skip llm_calls.jsonl files (they are huge and low-value); keep plenty of room to write the full replacement file.
2. Diagnose the single dominant weakness of the current harness.
3. Choose ONE main improvement this generation (you may also make small supporting tweaks). Be genuinely inventive — restructure the strategy if needed: e.g. different decomposition of the looking/drawing problem, multi-candidate sampling, programmatic image analysis via numpy to guide the model, self-built visual aids via ctx.save_image (crops, side-by-side composites, difference maps), tighter prompt formats, adaptive iteration policies. Do not just reword prompts.
4. Write the COMPLETE new harness file.

Return via the structured output: trace_observations (what you saw in the images), diagnosis, improvement_title (short), code (the full file)."""


def propose_child(arm: str, run_dir: Path, parent_file: Path, parent_label: str,
                  fitness_line: str, worst_lines: list[str],
                  archive_lines: list[str], train_dir: Path,
                  log_path: Path, prior_error: str | None = None) -> dict | None:
    prompt = build_meta_prompt(arm, parent_file.read_text(), parent_label,
                               fitness_line, worst_lines, archive_lines, train_dir)
    if prior_error:
        prompt += (f"\n\nNOTE: your previous attempt failed validation with this "
                   f"error — fix it:\n{prior_error}")
    archive_scope = f"Read({run_dir / 'archive'}/**)"
    r = call_llm(prompt, model=META_MODEL, system=META_SYSTEM,
                 schema=META_SCHEMA, effort="high",
                 allowed_tools=archive_scope, max_budget_usd=3.00,
                 timeout_s=900, log_path=log_path, tag=f"meta:{arm}")
    if r.error or not r.structured:
        return None
    d = r.structured
    d["meta_cost"] = r.cost_usd
    return d

"""Execution context handed to the (evolvable) harness. Budgets enforced here,
in the executor — never trusted to prompts (STOP lesson)."""
from __future__ import annotations

import json
import time
from pathlib import Path

from .llm import call_llm, CallBudget, BudgetExceeded
from .render import render_svg, extract_svg, save_png, RenderError

INNER_MODEL = "claude-haiku-4-5"
INNER_SYSTEM = ("You are a precise visual coding assistant. You look at images "
                "carefully and write exact SVG code. Follow the user's format "
                "instructions strictly.")

MAX_LLM_CALLS = 6
MAX_FEEDBACK = 3
MAX_RENDERS = 20
MAX_USD = 0.50


class Ctx:
    """API surface available to harness.solve(task, ctx).

    Fixed contract (harnesses may rely on exactly this):
      ctx.llm(prompt: str, images: list[str] | None = None) -> str
      ctx.render(svg: str) -> tuple[str | None, str | None]   # (png_path, error)
      ctx.feedback(svg: str) -> dict {"score": float 0..1, "critique": str}
      ctx.save_image(arr) -> str   # save an HxWx3 uint8 numpy array (or PIL
                                   # Image) as PNG; returns its path, usable in
                                   # ctx.llm(images=[...]). For self-built
                                   # visual aids: diff maps, overlays, crops.
      ctx.load_image(path) -> numpy array (HxWx3 uint8)  # read any png path
                                   # you have (target or renders) for analysis
      ctx.log(msg: str) -> None
      ctx.task  # dict: task_id, family, target_png, instruction
    Budgets (enforced): 6 llm calls, 3 feedback calls, 20 renders+images, $0.50.
    Exceeding a budget raises BudgetExceeded — return your best SVG before that.
    """

    def __init__(self, task: dict, arm: str, out_dir: Path, log_path: Path):
        self.task = {k: task[k] for k in ("task_id", "family", "target_png", "instruction")}
        self._family = task["family"]
        self._arm = arm
        self._out = Path(out_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._log_path = log_path
        self._budget = CallBudget(max_calls=MAX_LLM_CALLS, max_usd=MAX_USD)
        self._n_feedback = 0
        self._n_render = 0
        self._events: list[dict] = []
        self._feedback_cost = 0.0

    # -- LLM -----------------------------------------------------------------
    def llm(self, prompt: str, images: list[str] | None = None) -> str:
        r = call_llm(prompt, model=INNER_MODEL, system=INNER_SYSTEM,
                     images=images, budget=self._budget, log_path=self._log_path,
                     tag=f"inner:{self.task['task_id']}", max_budget_usd=0.30,
                     allowed_tools=f"Read({self._out}/**)")
        if r.error:
            raise RuntimeError(f"llm call failed: {r.error}")
        self._events.append({"t": "llm", "prompt_head": prompt[:120],
                             "n_images": len(images or []), "cost": r.cost_usd})
        return r.text

    # -- Rendering (free physics) -------------------------------------------
    def render(self, svg: str):
        if self._n_render >= MAX_RENDERS:
            raise BudgetExceeded("render budget exhausted")
        self._n_render += 1
        try:
            img = render_svg(svg)
        except RenderError as e:
            self._events.append({"t": "render_error", "err": str(e)[:200]})
            return None, str(e)
        p = save_png(img, self._out / f"render_{self._n_render:02d}.png")
        self._events.append({"t": "render", "path": p})
        return p, None

    # -- Feedback (THE ARM VARIABLE) ------------------------------------------
    def feedback(self, svg: str) -> dict:
        from .verifiers import judge_feedback, pixel_feedback
        if self._n_feedback >= MAX_FEEDBACK:
            raise BudgetExceeded("feedback budget exhausted")
        self._n_feedback += 1
        png, err = self.render(svg)
        if png is None:
            fb = {"score": 0.0, "critique": f"Your SVG failed to render: {err}"}
        elif self._arm == "pixel":
            fb = pixel_feedback(self.task["target_png"], png, self._family)
            fb = {"score": fb["score"], "critique": fb["critique"]}
        else:
            j = judge_feedback(self.task["target_png"], png,
                               log_path=self._log_path,
                               tag=f"judge:{self.task['task_id']}")
            self._feedback_cost += j.get("judge_cost") or 0.0
            fb = {"score": j["score"], "critique": j["critique"]}
        self._events.append({"t": "feedback", "n": self._n_feedback,
                             "score": fb["score"]})
        return fb

    # -- Self-built visual aids -----------------------------------------------
    def save_image(self, arr) -> str:
        import numpy as np
        from PIL import Image
        if self._n_render >= MAX_RENDERS:
            raise BudgetExceeded("render/image budget exhausted")
        self._n_render += 1
        img = arr if isinstance(arr, Image.Image) else Image.fromarray(
            np.asarray(arr, dtype="uint8"))
        p = self._out / f"aid_{self._n_render:02d}.png"
        img.convert("RGB").save(p)
        self._events.append({"t": "save_image", "path": str(p)})
        return str(p)

    def load_image(self, path: str):
        import numpy as np
        from PIL import Image
        return np.array(Image.open(path).convert("RGB"))

    # -- Logging ---------------------------------------------------------------
    def log(self, msg: str) -> None:
        self._events.append({"t": "note", "msg": str(msg)[:500]})

    # -- accounting (runner-side) ---------------------------------------------
    def usage(self) -> dict:
        return {"llm_calls": self._budget.calls, "llm_usd": round(self._budget.usd, 4),
                "feedback_calls": self._n_feedback, "renders": self._n_render,
                "judge_usd": round(self._feedback_cost, 4)}

    def dump_trace(self) -> None:
        (self._out / "events.json").write_text(json.dumps(self._events, indent=1))


API_CONTRACT_DOC = Ctx.__doc__

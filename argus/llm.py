"""Thread-safe wrapper around nested `claude -p` calls.

Every call is logged to a JSONL file (prompt hash, model, tokens, cost, latency)
so matched-compute accounting is exact. Budgets are enforced here, not trusted
to callers.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


class BudgetExceeded(Exception):
    pass


@dataclass
class LLMResult:
    text: str
    structured: Optional[dict]
    cost_usd: float
    in_tokens: int
    out_tokens: int
    latency_s: float
    model: str
    error: Optional[str] = None


@dataclass
class CallBudget:
    """Mutable per-solve budget. Shared across calls within one solve."""
    max_calls: int
    max_usd: float
    calls: int = 0
    usd: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def check_and_reserve(self) -> None:
        with self.lock:
            if self.calls >= self.max_calls:
                raise BudgetExceeded(f"call budget exhausted ({self.max_calls})")
            if self.usd >= self.max_usd:
                raise BudgetExceeded(f"dollar budget exhausted (${self.max_usd:.2f})")
            self.calls += 1

    def add_cost(self, usd: float) -> None:
        with self.lock:
            self.usd += usd


_log_lock = threading.Lock()


def _log(log_path: Path, rec: dict) -> None:
    with _log_lock:
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def call_llm(
    prompt: str,
    *,
    model: str = "claude-haiku-4-5",
    system: str = "You are a precise visual coding assistant.",
    images: Optional[list[str]] = None,
    schema: Optional[dict] = None,
    max_budget_usd: float = 0.60,
    timeout_s: int = 420,
    budget: Optional[CallBudget] = None,
    log_path: Optional[Path] = None,
    tag: str = "",
    retries: int = 2,
    effort: Optional[str] = None,
    allowed_tools: str = "Read",
) -> LLMResult:
    """One stateless vision-LM call via `claude -p`.

    Images are passed by absolute path; the model reads them with its Read tool.
    """
    if budget is not None:
        budget.check_and_reserve()

    img_block = ""
    if images:
        lines = [f"- {os.path.abspath(p)}" for p in images]
        img_block = (
            "First, use the Read tool to view these image files (all of them, in order):\n"
            + "\n".join(lines) + "\n\n"
        )
    full_prompt = img_block + prompt

    cmd = [
        "claude", "-p", full_prompt,
        "--model", model,
        "--system-prompt", system,
        "--exclude-dynamic-system-prompt-sections",
        "--allowedTools", allowed_tools,
        "--no-session-persistence",
        "--output-format", "json",
        "--max-budget-usd", str(max_budget_usd),
    ]
    if effort is not None:
        cmd += ["--effort", effort]
    if schema is not None:
        cmd += ["--json-schema", json.dumps(schema)]

    last_err = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            latency = time.time() - t0
            if r.returncode != 0:
                raise RuntimeError(f"claude rc={r.returncode}: {r.stderr[-400:]}")
            d = json.loads(r.stdout)
            if d.get("is_error"):
                raise RuntimeError(f"claude is_error: {str(d.get('result'))[:400]}")
            usage = d.get("usage", {})
            cost = float(d.get("total_cost_usd") or 0.0)
            res = LLMResult(
                text=d.get("result") or "",
                structured=d.get("structured_output"),
                cost_usd=cost,
                in_tokens=int(usage.get("input_tokens", 0))
                + int(usage.get("cache_creation_input_tokens", 0))
                + int(usage.get("cache_read_input_tokens", 0)),
                out_tokens=int(usage.get("output_tokens", 0)),
                latency_s=latency,
                model=model,
            )
            if budget is not None:
                budget.add_cost(cost)
            if log_path is not None:
                _log(log_path, {
                    "ts": time.time(), "tag": tag, "model": model,
                    "prompt_sha": hashlib.sha256(full_prompt.encode()).hexdigest()[:12],
                    "images": images or [], "cost_usd": cost,
                    "in_tokens": res.in_tokens, "out_tokens": res.out_tokens,
                    "latency_s": round(latency, 2), "attempt": attempt,
                    "structured": schema is not None,
                })
            return res
        except (subprocess.TimeoutExpired, RuntimeError, json.JSONDecodeError) as e:
            last_err = str(e)
            if log_path is not None:
                _log(log_path, {"ts": time.time(), "tag": tag, "model": model,
                                "error": last_err[:300], "attempt": attempt})
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1) + random.random() * 2)
    return LLMResult(text="", structured=None, cost_usd=0.0, in_tokens=0,
                     out_tokens=0, latency_s=0.0, model=model, error=last_err)

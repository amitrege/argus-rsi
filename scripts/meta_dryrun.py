"""One-off dry run of the meta-agent against real calibration traces, before
trusting it inside the loop. Validates: scoped Read works, schema output works,
generated code passes the validation ladder."""
import json
import py_compile
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from argus.meta import propose_child  # noqa: E402
from argus.worker import FORBIDDEN  # noqa: E402

run_dir = ROOT / "runs" / "metatest"
arch = run_dir / "archive"
train_dir = arch / "train-dry"
if not train_dir.exists():
    train_dir.mkdir(parents=True)
    src = ROOT / "runs" / "calibration" / "valpool"
    picked = 0
    scored = []
    for td in sorted(src.iterdir()):
        rj = td / "result.json"
        if rj.exists():
            scored.append((json.loads(rj.read_text())["verifier_score"], td))
    for _, td in sorted(scored)[:4]:
        shutil.copytree(td, train_dir / td.name)
        picked += 1
    print(f"copied {picked} low-scoring traces")

worst = []
for td in sorted(train_dir.iterdir()):
    r = json.loads((td / "result.json").read_text())
    worst.append(f"- {td.name} (verifier score {r['verifier_score']:.2f}): {td}")

prop = propose_child(
    arm="pixel", run_dir=run_dir,
    parent_file=ROOT / "argus" / "harness_v0.py", parent_label="gen000-v0",
    fitness_line="- validation fitness: 0.55 (illustrative)",
    worst_lines=worst, archive_lines=[], train_dir=train_dir,
    log_path=run_dir / "meta_calls.jsonl")

if prop is None:
    print("META CALL FAILED")
    sys.exit(1)
print("title:", prop["improvement_title"])
print("observations:", prop["trace_observations"][:400])
print("diagnosis:", prop["diagnosis"][:400])
print("cost: $", round(prop["meta_cost"], 3))
code = prop["code"]
dest = run_dir / "child.py"
dest.write_text(code)
m = FORBIDDEN.search(code)
print("forbidden-scan:", m.group(0) if m else "clean")
try:
    py_compile.compile(str(dest), doraise=True)
    print("compiles: yes;", len(code), "chars")
except py_compile.PyCompileError as e:
    print("COMPILE ERROR:", e)

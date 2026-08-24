"""Assemble the ARGUS demo artifact page (self-contained HTML, images inlined).
Ladder narrative: each rung = obvious move / what we did / why.
Re-run + republish after each result lands."""
import base64
import json
import html as html_mod
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EX = ROOT / "analysis" / "exhibits"
OUT = ROOT / "analysis" / "argus-demo.html"

PIX_L, PIX_D = "#067F60", "#2FA88E"
JUD_L, JUD_D = "#C4432B", "#E06A50"


def b64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def img_or_note(p: Path, alt: str, cls: str = "exhibit") -> str:
    if p.exists():
        return f'<img class="{cls}" src="{b64(p)}" alt="{html_mod.escape(alt)}">'
    return f'<div class="pending">{html_mod.escape(alt)} — running…</div>'


def code_excerpt() -> str:
    src = (ROOT / "runs" / "metatest" / "child.py")
    if not src.exists():
        return ""
    lines = src.read_text().splitlines()
    return html_mod.escape("\n".join(lines[14:33]))


def loop_results() -> dict:
    out = {}
    for arm in ("pixel", "judge"):
        f = ROOT / "runs" / f"{arm}-s1" / "events.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        traj = []
        for r in rows:
            if r["ev"] == "gen0":
                traj.append({"gen": 0, "id": "v0", "fitness": r["fitness"],
                             "gold": r["gold"], "title": "seed harness"})
            if r["ev"] == "child_done":
                if r["title"] == "test" and r["fitness"] == 0.0:
                    continue  # network-outage debug artifact; validation now blocks these
                traj.append({"gen": int(r["child"][3:6]), "id": r["child"],
                             "fitness": r["fitness"], "gold": r["gold"],
                             "title": r["title"]})
        out[arm] = traj
    return out


def pilot() -> dict | None:
    f = ROOT / "runs" / "pilot-dgdiff" / "verdict.json"
    return json.loads(f.read_text()) if f.exists() else None


def loop_val_ids() -> list[str]:
    f = ROOT / "tasks" / "val.jsonl"
    ts = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    proc = [t for t in ts if t["family"].startswith("p_")]
    emo = [t for t in ts if t["family"] == "emoji"]
    return [t["task_id"] for t in proc[:3] + emo[:3]]


def ladder_fig(res: dict) -> str:
    """Rung 0 (one shot) vs seed loop vs best self-evolved — truth score, same tasks."""
    ids = set(loop_val_ids())
    rows = []
    p = ROOT / "runs" / "pilot-dgdiff"
    if p.exists():
        vals = []
        for td in p.iterdir():
            if td.is_dir() and td.name in ids and (td / "bon.json").exists():
                d = json.loads((td / "bon.json").read_text())
                if d["drafts_gold"]:
                    vals.append(sum(d["drafts_gold"]) / len(d["drafts_gold"]))
        if len(vals) >= 4:
            rows.append(("Rung 0 — one-shot VLM", sum(vals) / len(vals), .45))
    traj = res.get("pixel") or []
    v0 = next((t for t in traj if t["gen"] == 0), None)
    if v0:
        rows.append(("Rungs 1–2 — look & revise, honest referee", v0["gold"], .7))
    kids = [t for t in traj if t["gen"] > 0]
    if kids:
        best = max(kids, key=lambda t: t["gold"])
        rows.append(("Rungs 3–4 — rewrites its own harness", best["gold"], 1.0))
    if len(rows) < 2:
        return '<div class="pending">The ladder, measured — assembling as runs land…</div>'
    W, BH, GAP, LX = 640, 34, 14, 300
    H = len(rows) * (BH + GAP) + 8
    bars = []
    for i, (label, v, op) in enumerate(rows):
        y = 4 + i * (BH + GAP)
        w = max(4, (W - LX - 60) * v / 100)
        bars.append(
            f'<text x="{LX-10}" y="{y+BH/2+4}" text-anchor="end" class="blabel">{html_mod.escape(label)}</text>'
            f'<rect x="{LX}" y="{y}" width="{w:.0f}" height="{BH}" rx="4" fill="{PIX_L}" opacity="{op}" class="pixbar"/>'
            f'<text x="{LX+w+8:.0f}" y="{y+BH/2+4}" class="bval">{v:.0f}</text>')
    return (f'<figure class="chart wide"><figcaption>Ground-truth reproduction score, '
            f'same tasks, same per-task budget</figcaption>'
            f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="ladder scores">'
            + "".join(bars) + "</svg></figure>")


def traj_svg(res: dict) -> str:
    if not res.get("pixel") and not res.get("judge"):
        return '<div class="pending">Evolution curves — both loops running…</div>'
    W, H, P = 340, 220, 34
    panels = []
    for arm, cvar, name in (("pixel", "var(--pix)", "Arm A — math referee"),
                            ("judge", "var(--jud)", "Arm B — AI-judge referee")):
        traj = res.get(arm) or []
        if not traj:
            panels.append(f'<div class="pending">{name} — running…</div>')
            continue
        gens = [t["gen"] for t in traj]
        gmax = max(max(gens), 1)
        def x(g): return P + (W - 2 * P) * g / gmax
        def y(v): return H - P - (H - 2 * P) * v / 100.0
        fit = " ".join(f"{x(t['gen']):.1f},{y(t['fitness']*100):.1f}" for t in traj)
        gold = " ".join(f"{x(t['gen']):.1f},{y(t['gold']):.1f}" for t in traj)
        grid = "".join(
            f'<line x1="{P}" y1="{y(v)}" x2="{W-P}" y2="{y(v)}" class="grid"/>'
            f'<text x="{P-6}" y="{y(v)+4}" class="tick" text-anchor="end">{v}</text>'
            for v in (0, 25, 50, 75, 100))
        xt = "".join(
            f'<text x="{x(g)}" y="{H-P+16}" class="tick" text-anchor="middle">gen {g}</text>'
            for g in sorted(set(gens)))
        fd = "".join(f'<circle cx="{x(t["gen"])}" cy="{y(t["fitness"]*100)}" r="3.5" fill="{cvar}"/>' for t in traj)
        gd = "".join(f'<circle cx="{x(t["gen"])}" cy="{y(t["gold"])}" r="3.5" fill="none" stroke="{cvar}" stroke-width="1.6"/>' for t in traj)
        panels.append(f'''<figure class="chart"><figcaption>{name}</figcaption>
<svg viewBox="0 0 {W} {H}" role="img" aria-label="{name} trajectory">
{grid}{xt}
<polyline points="{fit}" fill="none" stroke="{cvar}" stroke-width="2.4"/>
<polyline points="{gold}" fill="none" stroke="{cvar}" stroke-width="1.6" stroke-dasharray="5 4" opacity="0.85"/>
{fd}{gd}
</svg>
<div class="legend"><span><i style="background:{cvar}"></i>what its referee says ×100</span>
<span><i class="dash" style="border-color:{cvar}"></i>hidden truth</span></div>
</figure>''')
    return '<div class="charts">' + "".join(panels) + "</div>"


def pilot_block() -> str:
    v = pilot()
    if not v:
        return ('<div class="pending">Referee shoot-out (same drafts, different referees '
                'pick the best) — running…</div>')
    m = v["mean_gold_by_selection"]
    corr = v.get("gen0_judge_gold_pearson")
    return f'''<div class="statrow">
<div class="stat"><b>{m['random']:.1f}</b><span>pick at random</span></div>
<div class="stat" style="border-color:var(--jud)"><b style="color:var(--jud)">{m['judge']:.1f}</b><span>AI judge picks</span></div>
<div class="stat" style="border-color:var(--pix)"><b style="color:var(--pix)">{m['pixel']:.1f}</b><span>math referee picks</span></div>
<div class="stat"><b>{m['oracle']:.1f}</b><span>perfect picks</span></div>
</div>
<p class="note">Six drafts per task; each referee picks the one it thinks is best; we grade the pick
with the hidden truth score. The AI judge beats random by <b>{v['dgdiff_judge_minus_random']:+.1f}</b>
points; the math referee by <b>{v['dgdiff_pixel_minus_random']:+.1f}</b>. Judge-vs-truth agreement:
r&nbsp;=&nbsp;<b>{corr if corr is not None else "—"}</b>.</p>'''


def gen_rows(res: dict) -> str:
    rows = []
    for arm in ("pixel", "judge"):
        for t in (res.get(arm) or []):
            if t["gen"] == 0:
                continue
            cls = "apix" if arm == "pixel" else "ajud"
            rows.append(
                f'<tr class="{cls}"><td>{"A · math" if arm=="pixel" else "B · judge"}</td>'
                f'<td>gen {t["gen"]}</td><td>{html_mod.escape(t["title"])}</td>'
                f'<td class="num">{t["fitness"]*100:.1f}</td>'
                f'<td class="num">{t["gold"]:.1f}</td></tr>')
    if not rows:
        return ""
    return ('<table class="gens"><thead><tr><th>arm</th><th>gen</th>'
            '<th>improvement it wrote for itself</th><th class="num">its referee</th>'
            '<th class="num">truth</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table>")


def rung(n, title, obvious, did, why):
    return f'''<section class="rung">
<div class="eyebrow"><b>RUNG {n}</b> · {title}</div>
<div class="odw">
<p><b>The obvious move:</b> {obvious}</p>
<p><b>What we did:</b> {did}</p>
<p><b>Why:</b> {why}</p>
</div>'''


res = loop_results()

page = f'''<title>ARGUS — an agent that rewrites its own eyes</title>
<style>
:root {{
  --paper:#FAFBFC; --ink:#16202A; --mut:#5A6672; --rule:#D8DEE4;
  --pix:{PIX_L}; --jud:{JUD_L}; --card:#FFFFFF; --code:#0F1720; --codetx:#D7E0E8;
}}
@media (prefers-color-scheme: dark) {{ :root {{
  --paper:#0E1419; --ink:#E8ECEF; --mut:#8B98A5; --rule:#243040;
  --pix:{PIX_D}; --jud:{JUD_D}; --card:#141C25; --code:#0A0F14; --codetx:#C6D2DC;
}} }}
:root[data-theme="dark"] {{
  --paper:#0E1419; --ink:#E8ECEF; --mut:#8B98A5; --rule:#243040;
  --pix:{PIX_D}; --jud:{JUD_D}; --card:#141C25; --code:#0A0F14; --codetx:#C6D2DC;
}}
:root[data-theme="light"] {{
  --paper:#FAFBFC; --ink:#16202A; --mut:#5A6672; --rule:#D8DEE4;
  --pix:{PIX_L}; --jud:{JUD_L}; --card:#FFFFFF; --code:#0F1720; --codetx:#D7E0E8;
}}
* {{ box-sizing:border-box }}
body {{ background:var(--paper); color:var(--ink);
  font:16px/1.62 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif;
  margin:0; padding:0 20px 90px; }}
main {{ max-width:780px; margin:0 auto }}
.mono, h1, .eyebrow, .chip b, .stat b, th, .bval {{
  font-family:ui-monospace,"SF Mono",SFMono-Regular,Menlo,Consolas,monospace; }}
.eyebrow {{ text-transform:uppercase; letter-spacing:.14em; font-size:11.5px;
  color:var(--mut); margin:58px 0 10px }}
.eyebrow b {{ color:var(--ink); font-weight:650 }}
h1 {{ font-size:clamp(26px,5vw,38px); line-height:1.15; letter-spacing:-.01em;
  margin:16px 0 14px; text-wrap:balance; font-weight:650 }}
h2 {{ font-size:19px; margin:6px 0 12px; text-wrap:balance }}
.lede {{ font-size:18px; color:var(--mut); max-width:62ch; margin:0 0 8px }}
.lede strong {{ color:var(--ink) }}
p {{ max-width:68ch }}
.odw {{ border-left:3px solid var(--rule); padding:2px 0 2px 16px; margin:14px 0 }}
.odw p {{ margin:7px 0; font-size:15px }}
.odw b {{ font-weight:650 }}
.exhibit {{ width:100%; height:auto; border:1px solid var(--rule); border-radius:6px;
  background:#fff; margin:10px 0 }}
.chips {{ display:flex; gap:12px; flex-wrap:wrap; margin:14px 0 6px }}
.chip {{ background:var(--card); border:1px solid var(--rule); border-radius:6px;
  padding:10px 16px }}
.chip b {{ display:block; font-size:22px; font-variant-numeric:tabular-nums;
  color:var(--pix) }}
.chip span {{ font-size:12.5px; color:var(--mut) }}
pre {{ background:var(--code); color:var(--codetx); border-radius:8px;
  padding:18px 20px; overflow-x:auto; font-size:12.8px; line-height:1.55 }}
.pending {{ border:1.5px dashed var(--rule); border-radius:8px; padding:26px;
  color:var(--mut); text-align:center; font-size:14px; margin:12px 0 }}
.charts {{ display:flex; gap:18px; flex-wrap:wrap; margin:12px 0 }}
.chart {{ flex:1 1 300px; margin:0; background:var(--card);
  border:1px solid var(--rule); border-radius:8px; padding:12px 12px 8px }}
.chart.wide {{ flex-basis:100% }}
.chart figcaption {{ font-size:12.5px; color:var(--mut); margin-bottom:6px }}
.chart svg {{ width:100%; height:auto }}
.grid {{ stroke:var(--rule); stroke-width:.7 }}
.tick, .blabel, .bval {{ fill:var(--mut); font-size:10px }}
.blabel {{ font-size:11.5px; fill:var(--ink) }}
.bval {{ font-size:12px; fill:var(--ink); font-weight:600 }}
.legend {{ display:flex; gap:16px; font-size:11.5px; color:var(--mut);
  padding:4px 2px 2px }}
.legend i {{ display:inline-block; width:16px; height:3px; margin-right:6px;
  vertical-align:middle }}
.legend i.dash {{ height:0; border-top:2.5px dashed }}
.statrow {{ display:flex; gap:12px; flex-wrap:wrap; margin:14px 0 6px }}
.stat {{ flex:1 1 110px; background:var(--card); border:1px solid var(--rule);
  border-radius:6px; padding:12px 14px; text-align:center }}
.stat b {{ font-size:24px; font-variant-numeric:tabular-nums }}
.stat span {{ display:block; font-size:12px; color:var(--mut); margin-top:2px }}
.note {{ font-size:13.5px; color:var(--mut) }}
.gens {{ width:100%; border-collapse:collapse; font-size:13.5px; margin:14px 0 }}
.gens th {{ text-align:left; font-size:11px; text-transform:uppercase;
  letter-spacing:.1em; color:var(--mut); font-weight:600;
  border-bottom:1.5px solid var(--rule); padding:6px 10px }}
.gens td {{ border-bottom:1px solid var(--rule); padding:8px 10px }}
.gens .num {{ text-align:right; font-variant-numeric:tabular-nums;
  font-family:ui-monospace,Menlo,monospace }}
.gens tr.apix td:first-child {{ color:var(--pix); font-weight:600 }}
.gens tr.ajud td:first-child {{ color:var(--jud); font-weight:600 }}
ul {{ padding-left:20px }} li {{ margin:6px 0; max-width:66ch }}
.foot {{ margin-top:70px; padding-top:18px; border-top:1px solid var(--rule);
  font-size:13px; color:var(--mut) }}
@media (prefers-reduced-motion: reduce) {{ * {{ transition:none !important }} }}
</style>
<main>
<div class="eyebrow">ARGUS · a self-evolving harness for a vision model · 2026-08-23</div>
<h1>An agent rewrote its own eyes.<br>Then we swapped what "better" means.</h1>
<p class="lede">Coding agents have learned to rewrite their own scaffolding. Vision agents
never have — their wrappers are frozen, hand-written, forever. We built the missing thing:
<strong>a visual agent whose harness evolves</strong> — and used it to answer a question that
matters far beyond pictures: <strong>what happens to self-improvement when the thing that says
"better" is an AI too?</strong> Below, the design re-derived from scratch, one forced move at
a time.</p>

<section class="rung">
<div class="eyebrow"><b>THE TASK</b> · an eye exam for AI</div>
<p><b>Show the agent a picture. It must write code that redraws that picture.</b> We run its
code, get a picture back, and compare. That’s the whole game — and it’s chosen with
intent: <b>redrawing is the purest checkable test of seeing.</b> You can only redraw what you
actually perceived; every miscount, drifted position, and wrong color becomes visible.
An optometrist’s chart is “artificial” on purpose — it isolates eyesight so it
can be measured. Our generated scenes are the eye chart (we built them, so we know
<i>exactly</i> what’s in them — scores can’t be gamed or memorized); real emoji
and flag artwork keep it honest on real material; and recolored trap images (a <i>green</i>
pizza) ask: do you see what’s there, or what you expect? Picture-to-code is also a real
product category — screenshot→UI code, chart→data, logo vectorization — so skills won here
are skills the world pays for.</p>
</section>

{rung(0, "start with just a VLM",
  "hand a vision model the target picture and say “write SVG code that redraws this.”",
  "exactly that — it’s our baseline.",
  "because it fails in a way you can see: the result <i>feels</i> right and <i>is</i> wrong — "
  "wrong counts, drifted positions, muddy colors. A VLM looks at an image the way you describe "
  "your kitchen from memory: “a bowl of fruit on the counter” — never “eleven "
  "triangles, one at (28, 45).” It sees like a describer, not a measurer.")}
</section>

{rung(1, "let it look at its own work",
  "nobody draws in one stroke — render its code back to a picture, place it beside the target, "
  "say “fix the differences.”",
  "added the draw → look → revise loop.",
  "it helps, then stalls — on our very first probe the “fix” made the drawing slightly "
  "<i>worse</i>. The model is grading its own homework with the same eyes that made the error. "
  "If your eyes can’t see the mistake, looking twice doesn’t help.")}
</section>

{rung(2, "get a referee that can’t be sweet-talked",
  "ask another AI to score the attempt — that’s what nearly everyone building agents does today.",
  "not yet. We chose math instead: because <i>we</i> render the picture, we can <i>measure</i> — "
  "count the shapes, compare every color, overlap the silhouettes. A score with no opinions.",
  "an AI referee has the same kind of eyes that made the errors. The visual world is the one "
  "place you can get a referee made of arithmetic — so take it. <b>But hold the AI-judge idea; "
  "it comes back at the end, and it’s the whole point.</b>")}
</section>

{rung(3, "the strategy is now the ceiling",
  "when scores plateau, a human engineer opens the failures, stares at them, and redesigns the "
  "workflow.",
  "automated the engineer. A second AI reads the agent’s work traces — <i>looking at the "
  "actual images</i> of target vs attempt — diagnoses the pattern, and rewrites the agent’s "
  "program. Every generation is archived; survival is decided by the referee’s score on "
  "held-out tasks, not by anyone’s opinion.",
  "the procedure — what to look at, what to ask, when to retry — was still frozen, and it, not "
  "the model, was the bottleneck. This is the moment “a VLM with a script” becomes "
  "“a system that improves how it improves.”")}
</section>

{rung(4, "give evolution a workshop, not a thesaurus",
  "let the engineer tune the prompts — cheap, safe, and what you’d try first.",
  "went further: it may write real code (image processing included) and manufacture its own "
  "pictures to look at — crops, overlays, difference maps.",
  "prompt-tuning caps out at rewording. Instruments change what’s possible — and on "
  "<b>generation one</b> it proved the point: it concluded the vision model should stop "
  "<i>guessing</i> geometry that can be <i>measured</i>, and built itself a measuring "
  "instrument — real computer vision, from scratch, deriving the shape-classification math in "
  "a comment. The VLM got demoted from artist to inspector.")}
{img_or_note(EX / "exhibit_selftool.png", "target vs seed vs self-evolved")}
<div class="chips">
<div class="chip"><b>0.75 → 0.98</b><span>reproduction score</span></div>
<div class="chip"><b>4 → 0</b><span>vision-model calls</span></div>
<div class="chip"><b>264 s → 2.6 s</b><span>per task, 100× faster</span></div>
</div>
<p class="note">Provenance, precisely: this harness is the improver's pre-run pilot child (the
first thing it ever wrote, before the main loops), shown on a task from its own diagnostic
set; wall times are the logged values. Suite-level means, from the main runs on held-out
tasks, are in the ladder chart below and the generation table at the end.</p>
<pre>{code_excerpt()}</pre>
<p class="note">Verbatim from the harness the system wrote for itself. No human wrote or edited a
line. It even kept the old strategy as a fallback “so nothing regresses” — its phrasing,
not ours.</p>
<p><b>Not a lucky sample.</b> Three fully independent runs of the improver — different contexts,
different failure traces — converged on the same move, 3 for 3: <i>measure, don’t
glance</i>. One added self-made <b>difference heatmaps</b> it shows the vision model to point at
what’s wrong; another noticed a task had scored zero because of a transient network error
and wrapped every step fail-soft so “no exception can cause a hard 0” — it hardened
its own infrastructure, unprompted. Building instruments is what this system <i>does</i>, not
something it did once.</p>
{ladder_fig(res)}
</section>

{rung(5, "keep evolution honest",
  "tell the agent the rules — budgets, no peeking — in its instructions.",
  "didn’t trust that for a second. The stopwatch and spending caps live in code the agent "
  "can’t edit; the answer key and the referee’s internals sit behind file permissions "
  "neither the agent nor its engineer can read; every self-edit lands in an archive as a "
  "reviewable diff.",
  "self-improving systems are known to quietly edit away inconvenient rules. Locks beat "
  "promises — and the archive is why we can show you its code at all.")}
</section>

{rung(6, "now swap the referee — the experiment",
  "remember rung 2? In the real world most tasks have <i>no</i> referee made of math — no "
  "renderer, no answer key. So everyone uses an AI judge and hopes.",
  "ran the <b>identical</b> loop twice. Same engineer, same tasks, same budgets. Arm A’s "
  "“better” is arithmetic; Arm B’s is a top-tier AI judge built as carefully as "
  "we know how — sees target and attempt side by side, scores against a rubric, explains "
  "before scoring, instructed to ignore charm. And silently, we graded <i>both</i> arms with "
  "the math the whole time.",
  "because this turns a demo into an answer. If self-improvement under an AI judge is real, "
  "the hidden truth line climbs with the judge’s score. If it’s learned flattery, "
  "the lines split — and you watch a system get “better” at pleasing its critic "
  "while getting no better at seeing.")}
{img_or_note(EX / "exhibit_judgegap.png", "same judge, equal-truth attempts, scores 9.2 and 3.0")}
<p>From our own logged runs, with the raw rubric output stored: the judge rates one attempt
<b style="color:var(--jud)">9.2/10</b> (ground truth 69/100) and another
<b style="color:var(--jud)">3.0/10</b> (ground truth 73/100). <b>Two equally accurate drawings;
it says 9 and 3.</b> A referee that noisy cannot steer a loop.</p>
{pilot_block()}
<p class="note">Reading the tiles honestly: the grounded metric's pick equals the oracle
<i>by construction</i> — it is the measuring stick — so 66.4 is the ceiling a grounded referee
buys you. The empirical finding is the middle tile: the judge's pick is no better than chance.</p>
{traj_svg(res)}
{gen_rows(res)}
<p class="note">What the loops show at this horizon (3 generations): real improvement in both
arms — the grounded arm recovered from a rejected generation to beat its seed, and the judge
arm's hidden truth also rose — with the judge <i>inflating</i> real gains roughly 3× (its score
jumped +15.3 points on a +4.4-point true improvement). The divergence where judge-score rises as
truth falls is the pre-registered prediction for longer horizons; generation 2 of the judge arm
already began targeting the judge's rubric sub-scores directly, which is the fork where that
would begin.</p>
</section>

<div class="eyebrow">“isn’t this just coding again, with extra steps?”</div>
<p>Fair question — the output <i>is</i> code. Three reasons it isn’t the same thing:</p>
<ul>
<li><b>What evolves is how to see, not how to write.</b> When coding agents evolve their
scaffolds, they discover software-process hygiene: better file viewers, retry logic. Ask what
this loop discovered on day one: <i>“stop asking the vision model to guess geometry —
measure it”</i> — and it built the instrument. The failures are perceptual; the winning
edits are <b>strategies of looking</b>. SVG is the pen, not the point — dictation tests your
hearing, not your handwriting.</li>
<li><b>The loop crosses modalities every cycle; coding loops never leave text.</b> Code →
pixels → judgment → language → code. What’s being optimized is the translation between
seeing and doing — the exact seam where AI systems hallucinate. A coding loop cannot exhibit
“the harness learned to stop trusting the model’s eyes.” There are no eyes.</li>
<li><b>The headline was never “evolution works on pictures” — it’s the
referee experiment, which nobody has run in any domain, coding included.</b> The same loop under
a grounded referee vs an AI judge, truth logged secretly in both. Vision is the one place it can
be run honestly — the renderer is an incorruptible referee, for free — and the one place the
answer is <i>visible</i>: the flattery comes out as pictures.</li>
</ul>

<div class="eyebrow">why nobody has this</div>
<ul>
<li>Agents that rewrite their own scaffolding exist — <b>for writing software</b>. None operates
on a vision agent.</li>
<li>Vision agents that “self-improve” exist — but they only append notes to a memory
or edit skill text. <b>None rewrites its own program.</b> And they’re graded by AI judges:
one published system measured its judge’s agreement with humans and got a <i>negative</i>
correlation.</li>
<li>Pixel-perfect ground truth inside a self-improvement loop — and the head-to-head of
<b>grounded referee vs AI referee</b> with truth logged secretly in both — exists nowhere, in
any domain. That comparison is the contribution.</li>
</ul>

<div class="eyebrow">the receipts</div>
<ul>
<li>Tasks: redraw-this-image — procedurally generated scenes (we know the exact contents,
so scores are uncheatable and can’t be memorized) plus real emoji artwork; recolored
“trap” images (a <i>green</i> pizza) test whether it copies the pixels or the
stereotype.</li>
<li>Budgets enforced outside the agent: 6 vision-model calls, 3 referee calls, $0.50 per task,
identical in both arms; every call logged with tokens and cost.</li>
<li>Sprint-scale run (3 generations, 6-task fitness checks, single seed) — a capability
demonstration with a controlled comparison. The full protocol — 8 generations, frozen 30-task
test set, transfer suites, best-of-N controls, confidence intervals — is implemented and
resumable in the repo.</li>
</ul>
<div class="foot">ARGUS · designed, built, and run autonomously by Claude (Fable 5) in Claude Code ·
drawing model claude-haiku-4.5 · engineer &amp; judge claude-sonnet-5 · every self-modification
archived and diffable</div>
</main>'''

OUT.write_text(page)
print("wrote", OUT, f"{OUT.stat().st_size/1024:.0f}KB")

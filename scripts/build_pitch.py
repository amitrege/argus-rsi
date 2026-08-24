"""One-minute pitch deck — 5 slides, minimal text, CSS animation, arrow-key nav.
Self-contained HTML with all images inlined."""
import base64
import json
import html as html_mod
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "argus-pitch.html"


def b64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


IMG = {
    "avocado": ROOT / "tasks" / "img" / "emoji-1f951.png",
    "avocado_v0": ROOT / "runs" / "calibration" / "valpool" / "emoji-1f951" / "final.png",
    "count_target": ROOT / "runs" / "calibration" / "valpool" / "p_count-d1-s1007" / "target.png",
    "count_v0": ROOT / "runs" / "calibration" / "valpool" / "p_count-d1-s1007" / "final.png",
    "count_evolved": ROOT / "scratch" / "smoke" / "metachild" / "p_count-d1-s1007" / "final.png",
    "ball_target": ROOT / "tasks" / "img" / "emoji-1f3c0.png",
    "ball_attempt": ROOT / "scratch" / "smoke" / "judge" / "emoji-1f3c0" / "final.png",
}


def svg_lines() -> str:
    for line in (ROOT / "tasks" / "val_pool.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t["task_id"] == "emoji-1f951" and t.get("source_svg"):
            paths = re.findall(r"<path[^>]{20,90}", t["source_svg"])[:3]
            return html_mod.escape("\n".join(p[:64] + "…" for p in paths))
    return html_mod.escape('<path fill="#77B255" d="M35.24 21.393c…\n<path fill="#3E721D" d="M21.125 4.35c…')


page = f'''<title>ARGUS — one-minute pitch</title>
<style>
:root {{
  --bg:#0B1014; --ink:#F2F5F7; --mut:#7E8C99; --pix:#2FA88E; --jud:#E06A50;
  --card:#131B22; --rule:#26333F;
}}
* {{ box-sizing:border-box; margin:0 }}
html, body {{ height:100% }}
body {{ background:var(--bg); color:var(--ink); overflow:hidden;
  font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",system-ui,sans-serif; }}
.mono {{ font-family:ui-monospace,"SF Mono",Menlo,Consolas,monospace }}
.slide {{ position:absolute; inset:0; display:none; flex-direction:column;
  align-items:center; justify-content:center; gap:26px; padding:44px 6vw;
  text-align:center }}
.slide.active {{ display:flex }}
.kicker {{ font-family:ui-monospace,Menlo,monospace; text-transform:uppercase;
  letter-spacing:.22em; font-size:clamp(11px,1.2vw,14px); color:var(--mut) }}
h1 {{ font-family:ui-monospace,"SF Mono",Menlo,monospace; font-weight:650;
  font-size:clamp(26px,4.2vw,54px); line-height:1.14; letter-spacing:-.015em;
  text-wrap:balance; max-width:22ch }}
.sub {{ color:var(--mut); font-size:clamp(15px,1.6vw,21px); max-width:52ch }}
.sub b {{ color:var(--ink) }}
img.panel {{ border-radius:10px; background:#fff; border:1px solid var(--rule);
  box-shadow:0 18px 60px rgba(0,0,0,.45) }}
.row {{ display:flex; gap:clamp(14px,3vw,44px); align-items:center;
  justify-content:center; flex-wrap:wrap }}
.arrow {{ font-size:clamp(22px,3vw,40px); color:var(--mut) }}
.codecard {{ background:var(--card); border:1px solid var(--rule); border-radius:10px;
  padding:16px 20px; text-align:left; font-size:clamp(10px,1.1vw,13px);
  color:#9FD9C6; overflow:hidden; max-width:min(88vw,460px) }}
/* animations */
.active .rise {{ animation:rise .7s cubic-bezier(.2,.7,.2,1) both }}
.active .rise.d1 {{ animation-delay:.15s }} .active .rise.d2 {{ animation-delay:.3s }}
.active .rise.d3 {{ animation-delay:.5s }} .active .rise.d4 {{ animation-delay:.75s }}
.active .rise.d5 {{ animation-delay:1.05s }}
@keyframes rise {{ from {{ opacity:0; transform:translateY(26px) }} to {{ opacity:1 }} }}
.active .pop {{ animation:pop .55s cubic-bezier(.2,1.4,.3,1) both }}
.active .pop.d3 {{ animation-delay:.6s }} .active .pop.d4 {{ animation-delay:.85s }}
.active .pop.d5 {{ animation-delay:1.1s }}
@keyframes pop {{ from {{ opacity:0; transform:scale(.6) }} to {{ opacity:1 }} }}
.active .stamp {{ animation:stamp .5s cubic-bezier(.2,1.3,.3,1) both }}
.active .stamp.d4 {{ animation-delay:1.0s }} .active .stamp.d5 {{ animation-delay:1.8s }}
@keyframes stamp {{ from {{ opacity:0; transform:scale(2.1) rotate(-9deg) }}
  to {{ opacity:1; transform:scale(1) rotate(-4deg) }} }}
.ping {{ position:absolute; width:34px; height:34px; border:3px solid var(--jud);
  border-radius:50%; opacity:0 }}
.active .ping {{ animation:ping 1.6s ease-out 1s infinite }}
@keyframes ping {{ 0% {{ opacity:0; transform:scale(.4) }} 30% {{ opacity:1 }}
  100% {{ opacity:0; transform:scale(1.5) }} }}
/* slide 1 typing */
.type {{ white-space:pre; overflow:hidden; border-right:2px solid #9FD9C6;
  width:0 }}
.active .type {{ animation:type 1.6s steps(34) .5s forwards }}
@keyframes type {{ to {{ width:100% }} }}
/* slide 3 loop */
.loopwrap {{ width:min(78vw,700px) }}
.node {{ fill:var(--card); stroke:var(--rule); stroke-width:1.4 }}
.nlabel {{ fill:var(--ink); font:600 17px ui-monospace,Menlo,monospace }}
.nsub {{ fill:var(--mut); font:12px -apple-system,system-ui,sans-serif }}
.edge {{ stroke:var(--pix); stroke-width:3; fill:none; stroke-linecap:round;
  stroke-dasharray:10 12 }}
.active .edge {{ animation:dash 1.4s linear infinite }}
@keyframes dash {{ to {{ stroke-dashoffset:-44 }} }}
.chip {{ background:var(--card); border:1px solid var(--rule); border-radius:10px;
  padding:14px 22px }}
.chip b {{ display:block; font-family:ui-monospace,Menlo,monospace;
  font-size:clamp(20px,2.6vw,34px); color:var(--pix) }}
.chip span {{ font-size:clamp(11px,1.2vw,14px); color:var(--mut) }}
.badge {{ position:absolute; font-family:ui-monospace,Menlo,monospace;
  font-weight:700; border-radius:8px; padding:10px 16px;
  font-size:clamp(14px,1.8vw,22px); box-shadow:0 10px 40px rgba(0,0,0,.5) }}
.dots {{ position:fixed; bottom:22px; left:0; right:0; display:flex; gap:9px;
  justify-content:center; z-index:5 }}
.dot {{ width:8px; height:8px; border-radius:50%; background:var(--rule) }}
.dot.on {{ background:var(--ink) }}
.hint {{ position:fixed; bottom:18px; right:24px; color:var(--mut);
  font-size:12px; font-family:ui-monospace,Menlo,monospace }}
.closing {{ font-size:clamp(17px,2vw,24px); color:var(--ink); max-width:40ch }}
.closing em {{ color:var(--pix); font-style:normal }}
@media (prefers-reduced-motion: reduce) {{
  .active .rise,.active .pop,.active .stamp,.active .edge,.active .type,
  .active .ping {{ animation:none; opacity:1; width:auto; transform:none }} }}
</style>

<div class="slide s1 active">
  <div class="kicker rise">argus · the task</div>
  <h1 class="rise d1">AI can see. It can write.<br>It cannot draw.</h1>
  <p class="sub rise d2">Its only pen is <b>code</b>. So: look at this picture — write code that redraws it.</p>
  <div class="row">
    <div class="rise d2"><img class="panel" src="{b64(IMG['avocado'])}" width="200" height="200" alt="target avocado"><p class="sub">what it sees</p></div>
    <div class="arrow rise d3">→</div>
    <div class="rise d3"><div class="codecard mono"><div class="type">{svg_lines()}</div></div><p class="sub">the code it writes</p></div>
    <div class="arrow rise d4">→</div>
    <div class="rise d4"><img class="panel" src="{b64(IMG['avocado_v0'])}" width="200" height="200" alt="its actual attempt — recognizable but wrong"><p class="sub" style="color:var(--jud)">what came out</p></div>
  </div>
  <p class="sub rise d5">Recognizable… and wrong everywhere. Every miss is <b>measurable</b>.</p>
</div>

<div class="slide s2">
  <div class="kicker rise">the obvious way</div>
  <h1 class="rise d1">A vision model <span style="color:var(--jud)">describes</span>.<br>It doesn't measure.</h1>
  <div class="row rise d2" style="position:relative">
    <div style="position:relative">
      <img class="panel" src="{b64(IMG['count_target'])}" width="240" height="240" alt="target: 11 triangles">
      <div class="badge" style="background:var(--pix);color:#06251D;bottom:-14px;left:14px">the target</div>
    </div>
    <div style="position:relative">
      <img class="panel" src="{b64(IMG['count_v0'])}" width="240" height="240" alt="model attempt: same triangles, positions and sizes drifted">
      <div class="badge" style="background:var(--jud);color:#2B0B04;bottom:-14px;left:14px">every position drifted</div>
      <div class="ping" style="top:26%;left:60%"></div>
      <div class="ping" style="top:64%;left:22%;animation-delay:1.5s"></div>
    </div>
  </div>
  <p class="sub rise d3">Right shapes — wrong places, wrong sizes. Like recalling your kitchen: <b>"some triangles, roughly there."</b></p>
</div>

<div class="slide s3">
  <div class="kicker rise">our move</div>
  <h1 class="rise d1">Let the agent rewrite<br>its own eyes.</h1>
  <div class="loopwrap rise d2"><svg viewBox="0 0 700 250" role="img" aria-label="draw, score, rewrite loop">
    <rect class="node" x="20"  y="80" width="180" height="86" rx="12"/>
    <text class="nlabel" x="110" y="118" text-anchor="middle">LOOK &amp; DRAW</text>
    <text class="nsub"  x="110" y="140" text-anchor="middle">the agent, running its code</text>
    <rect class="node" x="260" y="80" width="180" height="86" rx="12"/>
    <text class="nlabel" x="350" y="118" text-anchor="middle">SCORE</text>
    <text class="nsub"  x="350" y="140" text-anchor="middle">a referee that can't be charmed</text>
    <rect class="node" x="500" y="80" width="180" height="86" rx="12"/>
    <text class="nlabel" x="590" y="118" text-anchor="middle">REWRITE</text>
    <text class="nsub"  x="590" y="140" text-anchor="middle">an AI reads the failures,</text>
    <text class="nsub"  x="590" y="156" text-anchor="middle">rewrites the agent's code</text>
    <path class="edge" d="M200 123 H258"/>
    <path class="edge" d="M440 123 H498"/>
    <path class="edge" d="M590 168 C590 225 110 225 110 168"/>
  </svg></div>
  <p class="sub rise d3">The model is frozen — <b>what evolves is how it's used</b>. Its code. Its failures. Its rewrite. No human in the loop.</p>
</div>

<div class="slide s4">
  <div class="kicker rise">generation one</div>
  <h1 class="rise d1">It stopped guessing —<br>and built itself an instrument.</h1>
  <div class="row rise d2">
    <div><img class="panel" src="{b64(IMG['count_target'])}" width="215" height="215" alt="target"><p class="sub">target</p></div>
    <div><img class="panel" src="{b64(IMG['count_v0'])}" width="215" height="215" alt="before"><p class="sub">before · glances</p></div>
    <div><img class="panel" src="{b64(IMG['count_evolved'])}" width="215" height="215" alt="after self-rewrite"><p class="sub" style="color:var(--pix)">after · <b>measures</b></p></div>
  </div>
  <div class="row">
    <div class="chip pop d3"><b>0.75 → 0.98</b><span>accuracy</span></div>
    <div class="chip pop d4"><b>4 → 0</b><span>vision-model calls</span></div>
    <div class="chip pop d5"><b>43× faster</b><span>2.6 s per image</span></div>
  </div>
  <p class="sub rise d5 mono" style="font-size:clamp(12px,1.3vw,15px)">wrote its own computer vision · derived the math: rect≈1.0 · ellipse≈π/4 · triangle≈0.5</p>
</div>

<div class="slide s5">
  <div class="kicker rise">the twist</div>
  <h1 class="rise d1">Then we swapped the referee<br>for an AI judge.</h1>
  <div class="row rise d2" style="position:relative">
    <div><img class="panel" src="{b64(IMG['ball_target'])}" width="215" height="215" alt="target basketball"><p class="sub">target</p></div>
    <div style="position:relative">
      <img class="panel" src="{b64(IMG['ball_attempt'])}" width="215" height="215" alt="attempt">
      <div class="badge stamp d4" style="background:var(--jud);color:#2B0B04;top:-18px;right:-24px;border:3px solid #F7B5A5">AI judge: 9/10</div>
      <div class="badge stamp d5" style="background:var(--pix);color:#06251D;bottom:-18px;left:-24px;border:3px solid #A8E8D6">math: 49.5/100</div>
      <p class="sub">same attempt</p>
    </div>
  </div>
  <div class="row">
    <div class="chip pop d4"><b style="color:var(--mut)">61.0</b><span>random pick of 6 drafts</span></div>
    <div class="chip pop d4"><b style="color:var(--jud)">60.9</b><span>the judge's pick</span></div>
    <div class="chip pop d5"><b style="color:var(--pix)">66.4</b><span>math's pick = the true best</span></div>
  </div>
  <p class="closing rise d5">Self-improvement is only as real<br>as the thing that says <em>"better."</em></p>
</div>

<div class="dots"></div>
<div class="hint">→ / space / click</div>
<button class="nav prev" aria-label="previous slide">‹</button>
<button class="nav next" aria-label="next slide">›</button>
<style>
.nav {{ position:fixed; bottom:14px; width:44px; height:44px; border-radius:50%;
  border:1px solid var(--rule); background:var(--card); color:var(--ink);
  font-size:22px; cursor:pointer; z-index:6; line-height:1 }}
.nav.prev {{ left:24px }} .nav.next {{ left:78px }}
.nav:hover {{ border-color:var(--mut) }}
</style>
<script>
const slides=[...document.querySelectorAll('.slide')];
const dots=document.querySelector('.dots');
slides.forEach((_,i)=>{{const d=document.createElement('div');d.className='dot'+(i?'':' on');dots.appendChild(d);}});
let i=0;
function go(n){{
  if(n<0||n>=slides.length)return;
  slides[i].classList.remove('active');
  [...dots.children][i].classList.remove('on');
  i=n; const s=slides[i];
  s.classList.add('active'); [...dots.children][i].classList.add('on');
  s.querySelectorAll('.rise,.pop,.stamp,.type').forEach(el=>{{
    el.style.animation='none'; void el.offsetWidth; el.style.animation='';}});
}}
addEventListener('keydown',e=>{{
  if(e.key==='ArrowRight'||e.key===' '||e.key==='PageDown')go(i+1);
  if(e.key==='ArrowLeft'||e.key==='PageUp')go(i-1);
}});
addEventListener('click',e=>{{
  if(e.target.closest('.nav')||e.target.closest('.dots'))return; go(i+1); }});
document.querySelector('.nav.next').addEventListener('click',()=>go(i+1));
document.querySelector('.nav.prev').addEventListener('click',()=>go(i-1));
dots.addEventListener('click',e=>{{
  const k=[...dots.children].indexOf(e.target); if(k>=0)go(k);
}});
</script>'''

OUT.write_text(page)
print("wrote", OUT, f"{OUT.stat().st_size/1024:.0f}KB")

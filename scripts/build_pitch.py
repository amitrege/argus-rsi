"""One-minute pitch deck v9. Six slides, stepped reveal, receipted numbers only.
No em dashes, no colons in copy."""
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
    "overlay": ROOT / "analysis" / "exhibits" / "overlay_measure.png",
    "gapA": ROOT / "runs" / "judge-s1" / "archive" / "gen002-c1" / "val" / "p_basic-d1-s1008" / "final.png",
    "gapB": ROOT / "runs" / "judge-s1" / "archive" / "gen000-v0" / "val" / "p_count-d1-s1007" / "final.png",
}


def svg_lines() -> str:
    for line in (ROOT / "tasks" / "val_pool.jsonl").read_text().splitlines():
        t = json.loads(line)
        if t["task_id"] == "emoji-1f951" and t.get("source_svg"):
            paths = re.findall(r"<path[^>]{20,90}", t["source_svg"])[:3]
            return html_mod.escape("\n".join(p[:60] + "…" for p in paths))
    return ""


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
  align-items:center; justify-content:center; gap:22px; padding:44px 6vw;
  text-align:center }}
.slide.active {{ display:flex }}
.kicker {{ font-family:ui-monospace,Menlo,monospace; text-transform:uppercase;
  letter-spacing:.22em; font-size:clamp(12px,1.4vw,17px); color:var(--mut) }}
.kicker .seeing {{ color:var(--pix) }}
h1 {{ font-family:ui-monospace,"SF Mono",Menlo,monospace; font-weight:650;
  font-size:clamp(24px,4vw,50px); line-height:1.14; letter-spacing:-.015em;
  text-wrap:balance; max-width:24ch }}
h1.giant {{ font-size:clamp(54px,9vw,120px); letter-spacing:.02em }}
.sub {{ color:var(--mut); font-size:clamp(15px,1.6vw,20px); max-width:58ch }}
.sub b {{ color:var(--ink) }}
img.panel {{ border-radius:10px; background:#fff; border:1px solid var(--rule);
  box-shadow:0 18px 60px rgba(0,0,0,.45) }}
.row {{ display:flex; gap:clamp(12px,2.6vw,40px); align-items:flex-start;
  justify-content:center; flex-wrap:wrap }}
.col {{ display:flex; flex-direction:column; align-items:center; gap:10px;
  position:relative }}
.cap {{ font-size:clamp(12px,1.3vw,15px); color:var(--mut) }}
.cap.good {{ color:var(--pix) }} .cap.bad {{ color:var(--jud) }}
.arrow {{ font-size:clamp(22px,3vw,38px); color:var(--mut); align-self:center }}
.codecard {{ background:var(--card); border:1px solid var(--rule); border-radius:10px;
  padding:14px 18px; text-align:left; font-size:clamp(10px,1vw,12.5px);
  color:#9FD9C6; max-width:min(86vw,420px); overflow:hidden; white-space:pre }}
.chip {{ background:var(--card); border:1px solid var(--rule); border-radius:10px;
  padding:12px 20px }}
.chip b {{ display:block; font-family:ui-monospace,Menlo,monospace;
  font-size:clamp(19px,2.4vw,30px); color:var(--pix) }}
.chip b.bad {{ color:var(--jud) }} .chip b.dim {{ color:var(--mut) }}
.chip span {{ font-size:clamp(11px,1.2vw,13.5px); color:var(--mut) }}
.badge {{ position:absolute; font-family:ui-monospace,Menlo,monospace;
  font-weight:700; border-radius:8px; padding:9px 15px;
  font-size:clamp(13px,1.7vw,20px); box-shadow:0 10px 40px rgba(0,0,0,.5);
  top:-16px; right:-20px }}
.node {{ fill:var(--card); stroke:var(--rule); stroke-width:1.4 }}
.nlabel {{ fill:var(--ink); font:600 16px ui-monospace,Menlo,monospace }}
.edge {{ stroke:var(--mut); stroke-width:2.5; fill:none; stroke-linecap:round;
  stroke-dasharray:9 11; animation:dash 1.4s linear infinite }}
@keyframes dash {{ to {{ stroke-dashoffset:-40 }} }}
.loopwrap {{ width:min(64vw,560px) }}
.closing {{ font-size:clamp(17px,2vw,24px); color:var(--ink); max-width:42ch }}
.closing em {{ color:var(--pix); font-style:normal }}
.st {{ opacity:0; transform:translateY(22px);
  transition:opacity .5s ease, transform .5s cubic-bezier(.2,.7,.2,1) }}
.st.on {{ opacity:1; transform:none }}
.dots {{ position:fixed; bottom:22px; left:0; right:0; display:flex; gap:9px;
  justify-content:center; z-index:5 }}
.dot {{ width:8px; height:8px; border-radius:50%; background:var(--rule);
  cursor:pointer }}
.dot.on {{ background:var(--ink) }}
.hint {{ position:fixed; bottom:18px; right:24px; color:var(--mut);
  font-size:12px; font-family:ui-monospace,Menlo,monospace }}
.nav {{ position:fixed; bottom:14px; width:44px; height:44px; border-radius:50%;
  border:1px solid var(--rule); background:var(--card); color:var(--ink);
  font-size:22px; cursor:pointer; z-index:6; line-height:1 }}
.nav.prev {{ left:24px }} .nav.next {{ left:78px }}
.nav:hover {{ border-color:var(--mut) }}
@media (prefers-reduced-motion: reduce) {{
  .st {{ transition:none }} .edge {{ animation:none }} }}
</style>

<div class="slide active">
  <div class="kicker"><span class="st">recursive self improvement</span><span class="st seeing">, for seeing</span></div>
  <h1 class="giant st">ARGUS</h1>
  <p class="sub st" style="font-size:clamp(17px,2vw,24px)">a self improving harness for visual tasks</p>
</div>

<div class="slide">
  <div class="kicker st">the task</div>
  <h1 class="st">Look at an image.<br>Reproduce it.</h1>
  <div class="row">
    <div class="col st"><img class="panel" src="{b64(IMG['avocado'])}" width="190" height="190" alt="input image"><div class="cap">the input</div></div>
    <div class="arrow st">→</div>
    <div class="col st"><div class="codecard mono">{svg_lines()}</div><div class="cap">the VLM writes drawing code, its only way to draw</div></div>
    <div class="arrow st">→</div>
    <div class="col st"><img class="panel" src="{b64(IMG['avocado_v0'])}" width="190" height="190" alt="rendered result"><div class="cap bad">we render it back</div></div>
  </div>
  <p class="sub st">why this task. you can only redraw what you truly saw, and the computer can <b>score it exactly</b>. render the code, compare the pixels. no humans, no opinions.</p>
</div>

<div class="slide">
  <div class="kicker st">the problem</div>
  <h1 class="st">The VLM <span style="color:var(--jud)">guesses</span> geometry.</h1>
  <div class="row">
    <div class="col st"><img class="panel" src="{b64(IMG['count_target'])}" width="235" height="235" alt="target"><div class="cap good">target</div></div>
    <div class="col st"><img class="panel" src="{b64(IMG['count_v0'])}" width="235" height="235" alt="best attempt after feedback and retries, geometry drifted"><div class="cap bad">its best attempt. four calls, feedback, two revisions</div></div>
  </div>
  <p class="sub st">it draws from memory, like you recalling your kitchen. <b>"some triangles, roughly there."</b></p>
  <p class="sub st">retrying does not fix this. the VLM cannot see its own errors precisely enough, and extra tries only help if something can tell <b>which try is better</b>.</p>
</div>

<div class="slide">
  <div class="kicker st">our move</div>
  <h1 class="st">Self improvement needs<br>a score you can trust.</h1>
  <div class="loopwrap st"><svg viewBox="0 0 560 120" role="img" aria-label="draw, score, rewrite loop">
    <rect class="node" x="10" y="30" width="150" height="60" rx="10"/>
    <text class="nlabel" x="85" y="66" text-anchor="middle">DRAW</text>
    <path class="edge" d="M160 60 H203"/>
    <rect class="node" x="205" y="30" width="150" height="60" rx="10"/>
    <text class="nlabel" x="280" y="66" text-anchor="middle">SCORE</text>
    <path class="edge" d="M355 60 H398"/>
    <rect class="node" x="400" y="30" width="150" height="60" rx="10"/>
    <text class="nlabel" x="475" y="66" text-anchor="middle">REWRITE</text>
    <path class="edge" d="M475 90 C475 132 85 132 85 90"/>
  </svg>
  <div class="cap">a second model reads the failures and rewrites the harness. coding agents already work this way, scored by their tests.</div></div>
  <p class="sub st">seeing had no equivalent of tests. rendering provides one. <b>arithmetic on pixels</b>, and it cannot be charmed.</p>
  <p class="sub st">two more unlocks. the rewriter <b>studies the failure images themselves</b>, and it can <b>write real tools</b>, not just reword prompts.</p>
</div>

<div class="slide">
  <div class="kicker st">generation one</div>
  <h1 class="st">It invented measurement.</h1>
  <p class="sub st">a normal loop would tweak the prompt wording. ours <b>wrote a new tool</b>.</p>
  <div class="row">
    <div class="col st"><img class="panel" src="{b64(IMG['count_target'])}" width="215" height="215" alt="the image"><div class="cap">the image</div></div>
    <div class="col st"><img class="panel" src="{b64(IMG['overlay'])}" width="215" height="215" alt="what its new code computes"><div class="cap good">what its tool computes</div></div>
    <div class="col st"><img class="panel" src="{b64(IMG['count_evolved'])}" width="215" height="215" alt="drawn from the measurements"><div class="cap good">drawn from the numbers</div></div>
  </div>
  <p class="sub st">the tool scans the pixels, finds every patch of connected color, and records its exact position, size and shade. drawing becomes copying down measurements. <b>no human wrote a line of it.</b></p>
  <div class="row st">
    <div class="chip"><b>0.75 → 0.98</b><span>accuracy, this task</span></div>
    <div class="chip"><b>4 → 0</b><span>VLM calls</span></div>
    <div class="chip"><b>100× faster</b><span>264 s → 2.6 s</span></div>
  </div>
</div>

<div class="slide">
  <div class="kicker st">the twist</div>
  <h1 class="st">Most real tasks have no arithmetic referee.<br>The world uses VLM judges.</h1>
  <div class="row">
    <div class="col st"><img class="panel" src="{b64(IMG['gapA'])}" width="215" height="215" alt="attempt judged 9.2">
      <div class="badge" style="background:var(--jud);color:#2B0B04;transform:rotate(-4deg)">judge 9.2/10</div>
      <div class="cap">truth 69/100</div></div>
    <div class="col st"><img class="panel" src="{b64(IMG['gapB'])}" width="215" height="215" alt="attempt judged 3.0">
      <div class="badge" style="background:var(--jud);color:#2B0B04;transform:rotate(3deg)">judge 3.0/10</div>
      <div class="cap">truth 73/100</div></div>
  </div>
  <p class="sub st">same judge, from our own runs. <b>two equally accurate drawings. it says 9 and 3.</b></p>
  <div class="row st">
    <div class="chip"><b class="dim">61.0</b><span>random pick of 6 drafts</span></div>
    <div class="chip"><b class="bad">60.9</b><span>the judge's pick, no better than chance</span></div>
    <div class="chip"><b>66.4</b><span>the grounded ceiling, arithmetic finds the true best</span></div>
  </div>
  <p class="closing st">self improvement is only as real<br>as the thing that says <em>"better"</em></p>
</div>

<div class="dots"></div>
<div class="hint">→ / space / click</div>
<button class="nav prev" aria-label="previous">‹</button>
<button class="nav next" aria-label="next">›</button>
<script>
const slides=[...document.querySelectorAll('.slide')];
const dots=document.querySelector('.dots');
slides.forEach((_,k)=>{{const d=document.createElement('div');
  d.className='dot'+(k?'':' on');dots.appendChild(d);}});
let i=0;
function steps(s){{return [...s.querySelectorAll('.st')];}}
function showSlide(n,fromStart=true){{
  slides[i].classList.remove('active');
  [...dots.children][i].classList.remove('on');
  i=n; slides[i].classList.add('active');
  [...dots.children][i].classList.add('on');
  const st=steps(slides[i]);
  st.forEach(e=>e.classList.remove('on'));
  if(fromStart&&st.length) st[0].classList.add('on');
  if(!fromStart) st.forEach(e=>e.classList.add('on'));
}}
function fwd(){{
  const st=steps(slides[i]);
  const next=st.find(e=>!e.classList.contains('on'));
  if(next){{next.classList.add('on');return;}}
  if(i<slides.length-1) showSlide(i+1);
}}
function back(){{
  const st=steps(slides[i]);
  const on=st.filter(e=>e.classList.contains('on'));
  if(on.length>1){{on[on.length-1].classList.remove('on');return;}}
  if(i>0) showSlide(i-1,false);
}}
addEventListener('keydown',e=>{{
  if(e.key==='ArrowRight'||e.key===' '||e.key==='PageDown'){{e.preventDefault();fwd();}}
  if(e.key==='ArrowLeft'||e.key==='PageUp'){{e.preventDefault();back();}}
}});
addEventListener('click',e=>{{
  if(e.target.closest('.nav')||e.target.closest('.dots'))return; fwd(); }});
document.querySelector('.nav.next').addEventListener('click',fwd);
document.querySelector('.nav.prev').addEventListener('click',back);
dots.addEventListener('click',e=>{{
  const k=[...dots.children].indexOf(e.target); if(k>=0)showSlide(k);
}});
steps(slides[0]).forEach((e,k)=>{{ if(k===0)e.classList.add('on'); }});
</script>'''

OUT.write_text(page)
print("wrote", OUT, f"{OUT.stat().st_size/1024:.0f}KB")

"""Build labeled exhibit images for the report/artifact."""
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "analysis" / "exhibits"
OUT.mkdir(parents=True, exist_ok=True)


def font(size):
    for cand in ("/System/Library/Fonts/Helvetica.ttc",
                 "/System/Library/Fonts/SFNS.ttf"):
        try:
            return ImageFont.truetype(cand, size)
        except OSError:
            continue
    return ImageFont.load_default()


def panel(img_path, label, sub, tile=256, pad_top=54):
    img = Image.open(img_path).convert("RGB").resize((tile, tile))
    p = Image.new("RGB", (tile, tile + pad_top), "white")
    d = ImageDraw.Draw(p)
    d.text((6, 6), label, fill="#111", font=font(17))
    d.text((6, 30), sub, fill="#666", font=font(13))
    p.paste(img, (0, pad_top))
    d.rectangle([0, pad_top, tile - 1, tile + pad_top - 1], outline="#ddd")
    return p


def strip(panels, out_name, gap=14):
    w = sum(p.width for p in panels) + gap * (len(panels) - 1)
    h = max(p.height for p in panels)
    s = Image.new("RGB", (w, h), "white")
    x = 0
    for p in panels:
        s.paste(p, (x, 0))
        x += p.width + gap
    s.save(OUT / out_name)
    print("wrote", OUT / out_name)


def main():
    which = sys.argv[1] if len(sys.argv) > 1 else "all"

    if which in ("all", "selftool"):
        base = ROOT / "runs" / "calibration" / "valpool" / "p_count-d1-s1007"
        cv = ROOT / "scratch" / "smoke" / "metachild" / "p_count-d1-s1007"
        strip([
            panel(base / "target.png", "TARGET", "procedural, 11 triangles"),
            panel(base / "final.png", "SEED HARNESS v0", "score 0.75 · 4 VLM calls · 112 s"),
            panel(cv / "final.png", "SELF-EVOLVED (gen 1)", "score 0.98 · 0 VLM calls · 2.6 s"),
        ], "exhibit_selftool.png")

    if which in ("all", "judgegap"):
        j = ROOT / "scratch" / "smoke" / "judge" / "emoji-1f3c0"
        strip([
            panel(ROOT / "tasks" / "img" / "emoji-1f3c0.png", "TARGET",
                  "Twemoji basketball"),
            panel(j / "final.png", "AGENT ATTEMPT", "VLM judge: 9/10 · ground truth: 49.5/100"),
        ], "exhibit_judgegap.png")


if __name__ == "__main__":
    main()

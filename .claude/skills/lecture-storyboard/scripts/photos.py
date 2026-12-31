"""Pictures of running slides for the eye: python photos.py <deck index.html> <slide-id> ... --out FOLDER [--phone]

One contact sheet per slide: the whole slide at its last step, and the scene of every step at three moments.
Reports console errors, scenes that stand still, words that do not fit, and in picture slides words and labels that meet, are cut or stand too low.
Needs a deck whose DeckRuntime has seek(step, seconds). Every step is tested at 0.5, 1.6 and 4.3 s: a label that is still sliding in may be reported; look before repairing.
"""
import argparse, base64, io, json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw
from selenium import webdriver
sys.stdout.reconfigure(encoding="utf-8")
p = argparse.ArgumentParser(); p.add_argument("deck", type=Path); p.add_argument("ids", nargs="*"); p.add_argument("--out", required=True); p.add_argument("--phone", action="store_true")
a = p.parse_args()
DECK = a.deck.resolve().parent
manifest = {s["slide_id"]: s for s in json.loads((DECK / "slide-manifest.json").read_text(encoding="utf-8"))["slides"]}
ids = a.ids or [f.stem for f in (DECK / "js/bodies").glob("[a-z]*.js")]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
MOMENTS = (0.5, 1.6, 4.3)


COLLIDE = """const s=document.querySelector('.child-slide.active'),box=e=>e.getBoundingClientRect(),seen=e=>+getComputedStyle(e).opacity>.5&&getComputedStyle(e).visibility!=='hidden';
const shown=e=>{for(let x=e;x&&x!==s;x=x.parentElement)if(!seen(x)||getComputedStyle(x).display==='none')return false;return true};
const words=[...s.querySelectorAll('.gm-text p')].filter(shown).map(e=>[e.textContent.slice(0,30),box(e),1]),labels=[...s.querySelectorAll('svg text')].filter(shown).filter(e=>e.textContent.trim()).map(e=>[e.textContent.trim().slice(0,30),box(e),0]);
const all=[...words,...labels,['headline',box(s.querySelector('.assertion-headline')),1]],bad=[],k=innerWidth/1920;
all.forEach((a,i)=>all.slice(i+1).forEach(b=>{const w=Math.min(a[1].right,b[1].right)-Math.max(a[1].left,b[1].left),h=Math.min(a[1].bottom,b[1].bottom)-Math.max(a[1].top,b[1].top);if(w>4*k&&h>12*k)bad.push(a[0]+' ON '+b[0])}));
all.slice(0,-1).forEach(a=>{if(a[1].left<0||a[1].right>innerWidth+1||a[1].bottom>866*k)bad.push('cut or too low: '+a[0])});return bad"""


def picture(d, i, steps):
    """A picture slide (SVG): whole slide at every step and moment; words and labels that meet are reported."""
    snap = lambda: Image.open(io.BytesIO(d.get_screenshot_as_png())).convert("RGB")
    problems, cells, big = [], [], None
    for n in range(1, steps + 1):
        shots = []
        for t in MOMENTS:
            d.execute_script("DeckRuntime.seek(arguments[0],arguments[1])", n, t); shots.append(snap())
            if not a.phone: problems += [f"step {n}: {x}" for x in d.execute_script(COLLIDE)]
        if shots[1].tobytes() == shots[2].tobytes(): problems.append(f"stands still in step {n}")
        cells.append(shots); big = shots[-1]
    problems = list(dict.fromkeys(problems)) + d.execute_script("return __e.slice()")
    W, cw = 1380, 460; H = round(W * big.height / big.width); ch = round(cw * big.height / big.width)
    sheet = big if a.phone else Image.new("RGB", (W, H + steps * (ch + 4)), "white")
    if not a.phone:
        sheet.paste(big.resize((W, H)), (0, 0))
        for r, shots in enumerate(cells):
            for c, s in enumerate(shots): sheet.paste(s.resize((cw, ch)), (c * cw, H + 4 + r * (ch + 4)))
    sheet.save(out / f"{i}{'-phone' if a.phone else ''}.png")
    return f"{'FAIL' if problems else 'ok  '} {i} (picture)" + "".join(f"\n       {x}" for x in problems)


def run(part):
    o = webdriver.FirefoxOptions(); o.add_argument("-headless")
    d = webdriver.Firefox(options=o)
    lines = []
    try:
        w, h = (390, 844) if a.phone else (1920, 1080)
        d.set_window_size(w, h)
        d.get((DECK / "index.html").as_uri())
        gap = d.execute_script("return [innerWidth, innerHeight]"); d.set_window_size(2 * w - gap[0], 2 * h - gap[1])
        d.execute_script("window.__e=[];addEventListener('error',e=>__e.push(e.message));const c=console.error;console.error=(...x)=>{__e.push(x.join(' '));c(...x)}")
        for i in part:
            d.execute_script("__e.length=0;location.hash=arguments[0]", "#/s/" + manifest[i]["fingerprint"])
            d.execute_async_script("const f=arguments[0],e=arguments[1];let n=0;(function w(){document.querySelector('.child-slide.active')?.dataset.slideId===f||n++>200?setTimeout(e,120):requestAnimationFrame(w)})()", i)
            steps = int(d.execute_script("return document.querySelector('.child-slide.active').dataset.steps||1"))
            drawn = d.execute_script("return Boolean(document.querySelector('.child-slide.active.gm'))")
            if drawn:
                lines.append(picture(d, i, steps)); continue
            grab = lambda n, t: Image.open(io.BytesIO(base64.b64decode(d.execute_script(
                "DeckRuntime.seek(arguments[0],arguments[1]);return document.querySelector('.child-slide.active canvas[data-scene]').toDataURL('image/png').split(',')[1]", n, t)))).convert("RGBA")
            cells, still = [], []
            for n in range(1, steps + 1):
                shots = [grab(n, t) for t in MOMENTS]
                if shots[1].tobytes() == shots[2].tobytes(): still.append(n)
                cells.append(shots)
            full = Image.open(io.BytesIO(d.get_screenshot_as_png())).convert("RGB")
            fit = d.execute_script("const s=document.querySelector('.child-slide.active'),b=s.querySelector('.scene-words');const r=s.querySelector('.assertion-headline').getBoundingClientRect(),p=s.querySelector('.scene-panel').getBoundingClientRect();return [b.scrollHeight-b.clientHeight, r.bottom-p.top, document.documentElement.scrollWidth-innerWidth]")
            cw = 460; ch = round(cw * cells[0][0].height / cells[0][0].width)
            top = full.resize((3 * cw, round(3 * cw * full.height / full.width))) if not a.phone else full
            sheet = Image.new("RGB", (max(top.width, 3 * cw), top.height + steps * (ch + 4)), "white"); sheet.paste(top, (0, 0))
            draw = ImageDraw.Draw(sheet)
            for r, shots in enumerate(cells):
                for c, s in enumerate(shots):
                    s = s.resize((cw, ch)); at = (c * cw, top.height + r * (ch + 4)); sheet.paste(s, at, s)
                    draw.text((at[0] + 5, at[1] + 3), f"step {r + 1}, {MOMENTS[c]} s", fill="#a00")
            sheet.save(out / f"{i}{'-phone' if a.phone else ''}.png")
            errors = d.execute_script("return __e.slice()")
            problems = [f"stands still in steps {still}"] * bool(still) + [f"words {fit[0]} px too tall"] * (fit[0] > 1 and not a.phone) + \
                       [f"headline meets panel by {fit[1]:.0f} px"] * (fit[1] > 0 and not a.phone) + [f"sideways {fit[2]} px"] * (fit[2] > 0) + errors
            lines.append(f"{'FAIL' if problems else 'ok  '} {i}" + "".join(f"\n       {x}" for x in problems))
    finally:
        d.quit()
    return lines


k = min(3, len(ids))  # more browsers at once make each other fail
with ThreadPoolExecutor(k) as pool:
    for lines in pool.map(run, [ids[i::k] for i in range(k)]): print("\n".join(lines))
print("pictures in", out)

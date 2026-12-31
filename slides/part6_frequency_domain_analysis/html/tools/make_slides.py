"""Write every slide page of the Part 6 deck from the storyboard: words, steps, sources, frame. No scene code.

Run again after each change of the storyboard; scenes in js/bodies/ are never touched.
"""
import html, json, re, subprocess, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene_queue
HTML = Path(__file__).resolve().parents[1]
DECK = HTML / "part6_frequency_domain_analysis"
BOARD = HTML.parent / "storyboard"
KIT = Path.home() / ".claude/skills/teaching-projection-design/scripts/house_deck.py"
source = BOARD / "edited.json"
board = json.loads((source if source.exists() else BOARD / "draft.json").read_text(encoding="utf-8"))
evidence = {e["id"]: e for e in json.loads((BOARD / "evidence.json").read_text(encoding="utf-8"))}
esc = lambda s: html.escape(s, quote=True)
LEAD = "Many signals look like a tangle in time. The frequencies inside tell what makes them."


def lines(text, width, size):
    """Rough number of lines of a text in a column of `width` px at font size `size` px."""
    return -(-len(text) * size * .54 // width)


def layout(s):
    """Column share and text size in --u (19.2 px at 1920x1080) so that the words fit beside the scene."""
    remember = s.get("remember", "")
    if not s["text"]:
        return 31, 2.95
    for share in (38, 42, 47):
        for size in (2.95, 2.7, 2.5):
            w, px = 1760 * share / 100, size * 19.2
            need = sum(lines(t, w, px) * px * 1.18 + 18 for t in s["text"])
            if remember:
                need += (lines(remember, w - 40, px) + 1) * px * 1.15 + 30
            if need <= 530:
                return share, size
    return 50, 2.5


def picture(s):
    """Page of a picture slide: checked drawing, words where its layout.json puts them. None when there is no checked drawing."""
    out = HTML / "scenes/jobs" / s["id"] / "out"
    if not scene_queue.passed(s["id"]): return None
    svg, js, pos = scene_queue.scene.load(out)
    svg = re.sub(r"<svg\b", '<svg data-scene class="gm-art" role="img" aria-label="' + esc(re.split(r"\s*Moves:", s["visual"])[0]) + '"', svg, count=1)
    svg = re.sub(r'viewBox="0 236 1920 \d+"', 'viewBox="0 236 1920 628"', svg, count=1)
    (DECK / f"js/bodies/{s['id']}.js").write_text(js, encoding="utf-8", newline="\n")
    step_of = {tag: n for n, a in enumerate(s["animation"], 1) for tag in re.findall(r"\[(Text \d|Remember)\]", a)}
    keep = lambda t: re.sub(r"(\d[\d,.–]*) (Hz|kHz|mHz|ms|s|mils|bins?|kW|rpm|dB|minutes|solar)\b", "\\1\u00a0\\2", esc(t)).replace("N log N", "N\u00a0log\u00a0N").replace("3.1–3.2", "3.1\u2060–\u20603.2")
    def para(key, step, inner, extra=""):
        q = pos[key]
        plate = " gm-plate" if q.get("plate") and key != "remember" else ""
        return f'    <p class="anim-step{plate}{extra}" data-step="{step}" style="--x:{q["x"]};--y:{max(q["y"], 256)};--w:{q["w"]}">{inner}</p>'
    words = [para(f"p{n}", step_of[f"Text {n}"], keep(t)) for n, t in enumerate(s["text"], 1)]
    if s.get("remember"): words.append(para("remember", step_of["Remember"], "<strong>Remember</strong> " + keep(s["remember"]), " pilot-remember"))
    names = dict.fromkeys(re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", x))).strip() for x in re.findall(r"<text\b.*?</text>", svg, re.S))
    return ['  <section class="gm-scene" data-panel aria-label="Animated scene">', svg, "  </section>",
            f'  <p class="label-list">{esc(" · ".join(n for n in names if n))}</p>', '  <div class="gm-text">', *words, "  </div>"]


def sources(s):
    refs, out = [evidence[e] for e in s["evidence"] if e in evidence], []
    if refs:
        out.append('  <nav class="ref-tiles stage-only" aria-label="Sources">')
        for e in refs:
            tip = esc(f'{e["who"]}, {e["source"]} ({e["year"]})')
            out.append(f'    <a class="ref-tile" href="{esc(e["url"])}" target="_blank" rel="noopener noreferrer" aria-label="Source: {tip}" data-tip="{tip}"></a>')
        out.append("  </nav>")
    return out


def page(s):
    head = f'data-slide-id="{s["id"]}" data-slide-title="{esc(s["headline"])}"'
    if s["kind"] == "cover":
        return (f'<article data-kind="cover" data-title="Cover" data-section="Opening" class="child-slide slide" {head}>\n'
                '  <div class="slide-backdrop" aria-hidden="true"></div>\n  <div class="free-area hero">\n    <div>\n'
                f'      <h1 class="hero-title">{esc(s["headline"])}</h1>\n'
                '      <p class="hero-text"><strong>Digital Signal Processing</strong><br>Part 6<br>Version 0.1.0 (draft)</p>\n    </div>\n'
                '    <svg class="hero-art special-icon" viewBox="0 0 120 120" aria-hidden="true"><path d="M8 40C18 12 28 12 38 40S58 68 68 40S88 12 98 40S108 60 112 60 M12 104H110 M34 104V74 M58 104V84 M82 104V94"/></svg>\n'
                '  </div>\n</article>\n')
    if s["kind"] == "roadmap":
        return f'<article data-kind="roadmap" data-section="Opening" class="child-slide slide" data-slide-id="{s["id"]}" data-slide-title="Topic road map"></article>\n'
    if s["kind"] == "outline":
        return f'<article data-kind="outline" data-topic="{s["topic"]}" class="child-slide slide" data-slide-id="{s["id"]}" data-slide-title="Lecture outline: {esc(s["headline"])}"></article>\n'
    step_of = {tag: n for n, a in enumerate(s["animation"], 1) for tag in re.findall(r"\[(Text \d|Remember)\]", a)}
    share, size = layout(s)
    topic = next((t for t in board["topics"] if t["n"] == s["topic"]), None)
    place = f'data-topic="{topic["n"]}"' if topic else 'data-section="Opening"'
    name = f'{topic["n"]}. {topic["name"]}' if topic else "Why frequency analysis"
    kind = "is-picture" if not s["text"] else "is-case" if s["kind"] == "why" else "is-lesson"
    if size == 2.5: kind += " is-tight"
    art = picture(s) if s["id"] in scene_queue.where else None
    if art:
        return "\n".join([f'<article class="child-slide slide pilot gm" {place} {head} data-steps="{len(s["animation"])}">',
                          f'  <div class="wayfinding-bar"><span>{esc(name)}</span></div>', f'  <h2 class="assertion-headline">{esc(s["headline"])}</h2>',
                          *art, *sources(s), "</article>", ""])
    out = [f'<article class="child-slide slide scene-slide {kind}" {place} {head} data-steps="{len(s["animation"])}" style="--share:{share}; --text:{size}">',
           f'  <div class="wayfinding-bar"><span>{esc(name)}</span></div>',
           f'  <h2 class="assertion-headline">{esc(s["headline"])}</h2>', '  <div class="scene-words">']
    if s["text"]:
        out.append('    <div class="scene-text">')
        out += [f'      <p class="anim-step" data-step="{step_of[f"Text {n}"]}">{esc(t)}</p>' for n, t in enumerate(s["text"], 1)]
        out.append("    </div>")
    if s.get("remember"):
        out.append(f'    <p class="scene-remember anim-step" data-step="{step_of["Remember"]}"><strong>Remember</strong> {esc(s["remember"])}</p>')
    alt = re.split(r"\s*Moves:", s["visual"])[0]
    out += ["  </div>", '  <section class="scene-panel" data-panel aria-label="Animated scene">',
            f'    <canvas data-scene role="img" aria-label="{esc(alt)}"></canvas>', "  </section>"]
    out += sources(s)
    return "\n".join(out + ["</article>", ""])


css = DECK / "css/theme.css"
base = re.sub(r"\n*/\* gm scenes \*/.*?/\* gm scenes end \*/\n", "\n", css.read_text(encoding="utf-8"), flags=re.S).rstrip()
css.write_text(base + "\n" + (scene_queue.SKILL / "assets/scene.css").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
for old in (DECK / "slides").glob("*.html"):
    old.unlink()
if "--fresh" in sys.argv:
    (DECK / "slide-manifest.json").unlink(missing_ok=True)
for n, s in enumerate(board["slides"], 1):
    (DECK / f"slides/sld{n}_{s['id'].replace('-', '_')}.html").write_text(page(s), encoding="utf-8", newline="\n")
topics = [{"name": t["name"], "points": t["take_home"]} for t in board["topics"]]
(DECK / "js/app.js").write_text(
    "// Generated by html/tools/make_slides.py. Topics in lecture order; icons come from topic-icons.js.\n"
    f"const TOPICS = {json.dumps(topics, ensure_ascii=False, indent=2)};\n"
    "DeckRuntime.start({\n"
    f"  lead: {json.dumps(LEAD)},\n"
    "  topics: TOPICS.map((topic, i) => ({...topic, icon: window.TopicIcons?.[i] || '<path d=\"M12 60H108\"/>'})),\n});\n", encoding="utf-8", newline="\n")
index = (DECK / "index.html").read_text(encoding="utf-8")
order = [s["id"] for s in board["slides"]]
bodies = [i for i in order if (DECK / f"js/bodies/{i}.js").exists()]
scripts = ["js/slide-content.js", "shared/house-frame.js", "shared/house-deck.js", "js/noise-data.js", "js/motion-kit.js", "js/dsp-kit.js",
           "js/topic-icons.js", "js/deck-runtime.js", *(f"js/bodies/{f.name}" for f in sorted((DECK / "js/bodies").glob("_*.js"))), *(f"js/bodies/{i}.js" for i in bodies), "js/app.js"]
index = re.sub(r'( *<script src="[^"]+"></script>\s*)+', "\n".join(f'  <script src="{x}"></script>' for x in scripts if (DECK / x).exists() or x == "js/slide-content.js") + "\n", index, count=1)
(DECK / "index.html").write_text(index, encoding="utf-8", newline="\n")
done = subprocess.run([sys.executable, str(KIT), "build", str(DECK)], capture_output=True, text=True, encoding="utf-8")
print((done.stdout.splitlines() or [""])[0], done.stderr[-800:], f"| scenes: {len(bodies)} of {sum(s['kind'] not in ('cover', 'roadmap', 'outline') for s in board['slides'])}")

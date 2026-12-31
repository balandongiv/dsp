"""Bring the storyboard into the deck. Run from anywhere: python make_slides.py

For every storyboard slide with a scene file js/bodies/<id>.js:
  - write slides/sld<n>_... once, with headline, text, remember line and sources word for word (an existing page is kept);
  - number all pages in storyboard order, load the scene files in index.html, run house_deck.py build.
Prints the address and step count of each scene slide, and any page whose words differ from the storyboard.
"""
import html, json, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DECK = HERE / 'part5_time_series_feature'
BOARD = HERE.parent / 'storyboard'
TOOL = Path.home() / '.claude/skills/teaching-projection-design/scripts/house_deck.py'
sys.stdout.reconfigure(encoding='utf-8')
board = json.loads((BOARD / 'draft.json').read_text('utf-8'))
slides, topics = board['slides'], {t['n']: t['name'] for t in board['topics']}
sources = {e['id']: f"{e['who']} ({e['year']})" for e in json.loads((BOARD / 'evidence.json').read_text('utf-8'))}
esc = lambda s: html.escape(s, quote=False)


def step_of(slide, mark):
    return next((i for i, a in enumerate(slide['animation'], 1) if mark in a), len(slide['animation']))


def page(s):
    topic = f'data-topic="{s["topic"]}"' if s['topic'] else f'data-section="{"Closing" if s["kind"] == "close" else "Opening"}"'
    where = f'{s["topic"]}. {topics[s["topic"]]}' if s['topic'] else ('Closing' if s['kind'] == 'close' else 'Opening')
    cite = '; '.join(sources[e] for e in s['evidence'])
    text = '\n'.join(f'    <p class="anim-step" data-step="{step_of(s, f"[Text {i}]")}">{esc(t)}</p>' for i, t in enumerate(s['text'], 1))
    if s['remember']:
        text += f'\n    <p class="pilot-remember anim-step" data-step="{step_of(s, "[Remember]")}"><strong>Remember</strong> {esc(s["remember"])}</p>'
    return f'''<article class="child-slide pilot {s['id']} slide" {topic} data-steps="{len(s['animation'])}" data-slide-id="{s['id']}" data-slide-title="{html.escape(s['headline'])}">
  <div class="wayfinding-bar"><span>{esc(where)}</span>{f'<span>{esc(cite)}</span>' if cite else ''}</div>
  <h2 class="assertion-headline">{esc(s['headline'])}</h2>
  <section class="pilot-scene" data-panel aria-label="Animated example">
    <canvas data-scene role="img" aria-label="{html.escape(s['visual'].split('Moves:')[0].strip())}"></canvas>
    <canvas data-captions aria-hidden="true"></canvas>
  </section>
  <div class="pilot-text">
{text}
  </div>
</article>
'''


pages = {}
for f in (DECK / 'slides').glob('*.html'):
    raw = f.read_text('utf-8')
    kind = re.search(r'data-kind="(\w+)"', raw)
    key = re.search(r'data-slide-id="([^"]+)"', raw)[1]
    if kind and kind[1] == 'outline':
        key = 'outline ' + re.search(r'data-topic="(\d+)"', raw)[1]
    pages[{'cover': 'cover', 'topic-road-map': 'road-map'}.get(key, key)] = f

order = []
for s in slides:
    key = f'outline {s["topic"]}' if s['kind'] == 'outline' else s['id']
    if key not in pages and (DECK / f'js/bodies/{s["id"]}.js').exists():
        f = DECK / f'slides/sld900_{s["id"]}.html'
        f.write_text(page(s), 'utf-8', newline='\n')
        pages[key] = f
    if key in pages:
        order.append(key)
assert set(order) == set(pages), set(pages) - set(order)
parked = []
for n, key in enumerate(order, 1):  # two passes, so that no name is taken
    tail = re.sub(r'^sld\d+_', '', pages[key].name)
    parked.append((pages[key].rename(pages[key].with_name(f'tmp{n}_{tail}')), f'sld{n}_{tail}'))
for f, name in parked:
    f.rename(f.with_name(name))

index = DECK / 'index.html'
raw = re.sub(r'  <script src="js/bodies/[^"]+"></script>\n', '', index.read_text('utf-8'))
bodies = ''.join(f'  <script src="js/bodies/{k}.js"></script>\n' for k in order if (DECK / f'js/bodies/{k}.js').exists())
index.write_text(raw.replace('  <script src="js/app.js">', bodies + '  <script src="js/app.js">'), 'utf-8', newline='\n')
subprocess.run([sys.executable, str(TOOL), 'build', str(DECK)], check=True, stdout=subprocess.DEVNULL)

plain = lambda s: re.sub(r'[\s()÷/·×⁄]+', '', html.unescape(s))
by_id = {s['id']: s for s in slides}
for e in json.loads((DECK / 'slide-manifest.json').read_text('utf-8'))['slides']:
    s = by_id.get(e['slide_id'])
    if not s or s['kind'] in ('cover', 'roadmap', 'outline'):
        continue
    raw = (DECK / e['source']).read_text('utf-8')
    words = plain(re.sub(r'<[^>]+>', '', raw))
    lost = [t for t in [s['headline'], *s['text'], s['remember']] if plain(t) not in words]
    print(f"{e['order']:>3} {s['id']:<30} {e['fingerprint']}:{','.join(map(str, range(1, len(s['animation']) + 1)))}" + (f'   WORDS DIFFER: {lost}' if lost else ''))
print(len(order), 'pages;', sum(s['kind'] not in ('cover', 'roadmap', 'outline') and s['id'] not in pages for s in slides), 'scene slides still to build')

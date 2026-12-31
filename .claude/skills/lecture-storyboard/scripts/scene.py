"""Animated picture scenes for HTML slides: one brief, one minimum level, any LLM provider.
  scene.py brief <part> <id> [--files]   jobs/<id>/prompt.md  (--files: for an agent that can read and write files, e.g. Codex or Claude)
  scene.py check <folder> [id]           minimum level and contract of one answer (scene.svg.js, scene.js, layout.json); exit 1 = return it
  scene.py apply <part> <id> <folder> <deck>   put a checked answer into a deck; the words come from the storyboard
Jobs stand in slides/<part>/html/scenes/ ; the composition per slide in directions.json there."""
import html, json, re, sys
from pathlib import Path
SKILL = Path(__file__).resolve().parents[1]
ROOT = SKILL.parents[2]
REF = SKILL / 'assets/scene_reference'
FLOOR = {'shapes': 100, 'groups': 15, 'svg_kb': 15, 'js_kb': 5}      # lowest accepted slide: 122 / 19 / 19.6 / 9.6
SHAPE = r'<(?:path|rect|circle|ellipse|line|polygon|polyline|use)\b'
FORBIDDEN = r'<(?:style|script|image|foreignObject|filter)\b|(?:linear|radial)Gradient|https?://(?!www\.w3\.org)|setTimeout|setInterval|requestAnimationFrame|fetch\(|eval\(|innerHTML|\bimport\b'

def slide(part, sid):
    board = ROOT / 'slides' / part / 'storyboard'
    data = json.loads(next(p for p in (board / 'edited.json', board / 'draft.json') if p.exists()).read_text('utf-8'))
    return next(s for s in data['slides'] if s['id'] == sid)

def brief(part, sid, files):
    s, home = slide(part, sid), ROOT / 'slides' / part / 'html/scenes'
    direction = json.loads((home / 'directions.json').read_text('utf-8')).get(sid)
    if not direction: sys.exit(f'{sid}: write its composition into {home / "directions.json"} first (see references/scene-quality.md)')
    out = [f'Slide id: `{sid}`', f'Headline (set by the program): {s["headline"]}', '', 'Sentences (set by the program, never repeat them in the drawing):']
    out += [f'- p{i}: "{t}"' for i, t in enumerate(s['text'], 1)]
    if s['remember']: out.append(f'- remember: "Remember {s["remember"]}" (stands on a pale plate)')
    out += ['', 'Allowed labels in the drawing: ' + ', '.join(s['labels']), '', f'Steps ({len(s["animation"])}); [Text n] means that sentence pn appears with this step:']
    out += [f'{i}. {a}' for i, a in enumerate(s['animation'], 1)]
    out += ['', 'What the scene is about: ' + s['visual'], 'Why: ' + s['rationale'], '', '**Composition, decided by the art director (build this):** ' + direction]
    text = re.sub(r'\A<!--.*?-->\n', '', (SKILL / 'references/scene-brief.md').read_text('utf-8'), flags=re.S)
    text = text.replace('REFERENCE', (REF / 'style_excerpt.svg').read_text('utf-8').strip()).replace('SLIDE-ID', sid).replace('# The slide\nSLIDE', '# The slide\n' + '\n'.join(out))
    job = home / 'jobs' / sid; job.mkdir(parents=True, exist_ok=True)
    if files:
        rel = lambda p: p.relative_to(ROOT).as_posix()
        text += f'''
# You can read and write files
- Look at `{rel(REF)}/reference.png` first: four finished slides, the level to reach. Then read one complete example, `{rel(REF)}/why-one-spike/` (three files). Copy its care and its technique, not its layout or objects.
- Write the three files into `{rel(job)}/out/` (not as code blocks). The first line of `scene.svg.js` is then ``const ART = ` ``; leave the FILE markers out. Do not use the deck's canvas kit; read no other rule files.
- Run `python {rel(Path(__file__).resolve())} check {rel(job)}/out {sid}` and repair until it passes. Then render the drawing, look at the picture beside `reference.png`, and improve what looks simpler, cut, crowded or floating. At least one such round.
'''
    (job / 'prompt.md').write_text(text, 'utf-8'); print(job / 'prompt.md', len(text), 'characters')

def recover(folder):
    """A chat answer whose blocks were not recognised: split _response.md at its FILE markers."""
    r = folder / '_response.md'
    if not r.exists(): return
    parts = re.split(r'^.*?FILE:\s*(scene\.svg\.js|scene\.js|layout\.json)\b.*$', r.read_text('utf-8'), flags=re.M)
    for name, body in zip(parts[1::2], parts[2::2]):
        if (folder / name).exists(): continue
        body = re.sub(r'\n(?:JavaScript|JSON|Code snippet|```\w*)\s*$', '', body.rstrip()).strip()
        body = re.sub(r'\A(?:```\w*|JavaScript|JSON|Code snippet)\s*\n', '', body)   # the chat's own label of the block
        if name == 'layout.json': body = body[body.find('{'):body.rfind('}') + 1]
        (folder / name).write_text(body + '\n', 'utf-8'); print('recovered', name)

def tidy(folder):
    """Small faults with one safe answer are corrected here, so a good drawing is not returned for them."""
    f = folder / 'scene.svg.js'
    if f.exists(): f.write_text(re.sub(r'font-size="3[4-9](?:\.\d+)?"', 'font-size="40"', f.read_text('utf-8')), 'utf-8')
    f = folder / 'scene.js'
    if f.exists(): f.write_text(re.sub(r"\.innerHTML\s*=\s*(?:''|\"\")", '.replaceChildren()', f.read_text('utf-8')), 'utf-8')
    f = folder / 'layout.json'
    if f.exists():
        try: pos = json.loads(f.read_text('utf-8'))
        except ValueError: return
        for q in pos.values():
            if 230 <= q.get('y', 0) < 256: q['y'] = 256
        f.write_text(json.dumps(pos, indent=1), 'utf-8')

def load(folder):
    recover(folder); tidy(folder)
    svg = next((p for p in (folder / 'scene.svg.js', folder / 'scene.svg') if p.exists()), None)
    missing = [n for n in ('scene.js', 'layout.json') if not (folder / n).exists()] + ([] if svg else ['scene.svg.js'])
    if missing: sys.exit(f'RETURN: missing {missing}')
    art = re.search(r'<svg\b.*</svg>', svg.read_text('utf-8'), re.S)
    if not art: sys.exit('RETURN: the drawing is cut off, no complete <svg>…</svg>')
    return re.sub(r'<!--.*?-->', '', art[0], flags=re.S), (folder / 'scene.js').read_text('utf-8'), json.loads((folder / 'layout.json').read_text('utf-8'))

def check(folder, sid=None):
    svg, js, pos = load(folder); bad, warn = [], []
    made = len(re.findall(r'createElementNS|\b_?mk\(', js))
    have = {'shapes': len(re.findall(SHAPE, svg)), 'groups': len(re.findall(r'<g\b', svg)), 'svg_kb': round(len(svg) / 1000, 1), 'js_kb': round(len(js) / 1000, 1)}
    print(have, 'made in script:', made)
    bad += [f'{k} {have[k]} is under the minimum {v}: draw the objects with their real parts' for k, v in FLOOR.items() if have[k] < v]
    if f := sorted(set(re.findall(FORBIDDEN, svg + js))): bad.append(f'forbidden: {f}')
    if c := sorted(set(re.findall(r'(?:fill|stroke)="(#[0-9a-fA-F]{3,8}|rgb[^"]*)"', svg)) - {'#fff', '#ffffff', '#f2f6fb'}): warn.append(f'colours outside the palette: {c}')
    ids = re.findall(r'\bid="([^"]+)"', svg)
    if d := {i for i in ids if ids.count(i) > 1}: bad.append(f'double ids: {sorted(d)}')
    if sid:
        if p := [i for i in ids if not i.startswith(sid + '-')]: bad.append(f'ids without "{sid}-": {p[:5]}')
        if m := sorted({i for i in re.findall(r"""['"`]#(%s-[\w-]+)['"`]""" % re.escape(sid), js) if i not in ids and i not in js.replace('#' + i, '')}): bad.append(f'the script looks for ids that do not exist: {m}')
        if f"Scene.register('{sid}'" not in js and f'Scene.register("{sid}"' not in js: bad.append('no Scene.register for this slide')
    if m := re.search(r'^\s*(JavaScript|JSON|Code snippet|```\w*)\s*$', js, re.M): bad.append(f'a line that is not code stops the script: {m[1]}')
    small = [float(x) for x in re.findall(r'<text\b[^>]*font-size="([\d.]+)', svg) if float(x) < 40]
    if small: bad.append(f'labels under 40 px: {small}')
    moves = len(re.findall(r'setAttribute|\.style\.|translate|rotate|scale\(', js))
    if moves < 5: warn.append(f'only {moves} places in the script that move something: watch the running slide')
    for k, p in pos.items():
        if p['x'] < 100 or p['x'] + p['w'] > 1820 or p['y'] < 250 or p['y'] > 806: bad.append(f'{k} stands outside the text area: {p}')
    for w in warn: print('LOOK:', w)
    for b in bad: print('RETURN:', b)
    print('check passed; now look at it beside reference.png' if not bad else f'{len(bad)} faults')
    return bool(bad)

def apply(part, sid, folder, deck):
    s = slide(part, sid); svg, js, pos = load(folder)
    svg = re.sub(r'<svg\b', '<svg data-scene class="gm-art"', svg, count=1)
    svg = re.sub(r'viewBox="0 236 1920 \d+"', 'viewBox="0 236 1920 628"', svg, count=1)   # ends at 80 % of the slide height
    step = lambda mark: next((i for i, a in enumerate(s['animation'], 1) if mark in a), len(s['animation']))
    nobreak = lambda t: re.sub(r'(\S+ [=≈] \S+(?: [mk]?m/s²| [mµ]?[msg]\b)?|\S+ m/s²\S*)', r'<span style="white-space:nowrap">\1</span>', html.escape(t, quote=False))
    def para(key, mark, inner, cls=''):
        p = pos[key]; cls += ' gm-plate' if p.get('plate') and key != 'remember' else ''
        return f'    <p class="anim-step{cls}" data-step="{step(mark)}" style="--x:{p["x"]};--y:{max(p["y"], 256)};--w:{p["w"]}">{inner}</p>'
    names = html.escape(' · '.join(dict.fromkeys(re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', '', x))).strip() for x in re.findall(r'<text\b.*?</text>', svg, re.S))), quote=False)   # readable list for phones
    words = [para(f'p{i}', f'[Text {i}]', nobreak(t)) for i, t in enumerate(s['text'], 1)]
    if s['remember']: words.append(para('remember', '[Remember]', '<strong>Remember</strong> ' + nobreak(s['remember']), ' pilot-remember'))
    page = next(p for p in (deck / 'slides').glob('*.html') if f'data-slide-id="{sid}"' in p.read_text('utf-8'))
    raw = page.read_text('utf-8'); tag = re.search(r'<article[^>]*>', raw)[0].replace(' data-wide-scene=""', '')
    if ' gm ' not in tag: tag = tag.replace('class="child-slide pilot', 'class="child-slide pilot gm')
    top = re.search(r'  <div class="wayfinding-bar">.*?</h2>', raw, re.S)[0]
    page.write_text(f'{tag}\n{top}\n  <section class="gm-scene" data-panel aria-label="Animated example">\n{svg}\n  </section>\n  <p class="label-list">{names}</p>\n  <div class="gm-text">\n' + '\n'.join(words) + '\n  </div>\n</article>\n', 'utf-8', newline='\n')
    (deck / f'js/bodies/{sid}.js').write_text(js, 'utf-8', newline='\n')
    css = deck / 'css/theme.css'; c = css.read_text('utf-8')
    c = re.sub(r'\n*/\* gm scenes \*/.*?/\* gm scenes end \*/\n', '', c, flags=re.S)
    css.write_text(c.rstrip() + '\n' + (SKILL / 'assets/scene.css').read_text('utf-8'), 'utf-8', newline='\n')
    print('applied', page.name)

if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if x != '--files']
    if a[:1] == ['brief']: brief(a[1], a[2], '--files' in sys.argv)
    elif a[:1] == ['check']: sys.exit(check(Path(a[1]), a[2] if len(a) > 2 else None))
    elif a[:1] == ['apply']: apply(a[1], a[2], Path(a[3]), Path(a[4]))
    else: sys.exit(__doc__)

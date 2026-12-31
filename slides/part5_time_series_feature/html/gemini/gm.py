"""Bridge between the storyboard and Gemini for single scenes.
  python gm.py brief <id>          -> jobs/<id>/prompt.md   (direction from directions.json)
  python gm.py apply <id> <deck>   -> puts jobs/<id>/out/{scene.svg,scene.js,layout.json} into a deck copy, words from the storyboard
"""
import html, json, re, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
S = {s['id']: s for s in json.loads((HERE.parents[1] / 'storyboard/draft.json').read_text('utf-8'))['slides']}
cmd, sid = sys.argv[1:3]; s = S[sid]; job = HERE / 'jobs' / sid

def brief():
    direction = json.loads((HERE / 'directions.json').read_text('utf-8'))[sid]
    lines = [f'Slide id: `{sid}`', f'Headline (set by the program): {s["headline"]}', '', 'Sentences (set by the program, never repeat them in the SVG):']
    lines += [f'- p{i}: "{t}"' for i, t in enumerate(s['text'], 1)]
    if s['remember']: lines.append(f'- remember: "Remember {s["remember"]}" (stands on a pale plate)')
    lines += ['', f'Allowed labels in the SVG: {", ".join(s["labels"])}', '', f'Steps ({len(s["animation"])}); [Text n] means that sentence pn appears with this step:']
    lines += [f'{i}. {a}' for i, a in enumerate(s['animation'], 1)]
    lines += ['', f'What the scene is about: {s["visual"]}', f'Why: {s["rationale"]}', '', '**Composition, decided by the art director (build this):** ' + direction]
    text = (HERE / 'base.md').read_text('utf-8').replace('REFERENCE', (HERE / 'reference.svg').read_text('utf-8').strip()).replace('SLIDE-ID', sid)
    text = text.replace('# The slide\nSLIDE', '# The slide\n' + '\n'.join(lines))
    job.mkdir(parents=True, exist_ok=True); (job / 'prompt.md').write_text(text, 'utf-8'); print(job / 'prompt.md', len(text), 'characters')

def apply(deck):
    out = job / (sys.argv[4] if len(sys.argv) > 4 else 'out')
    raw_svg = next(p for p in (out / 'scene.svg.js', out / 'scene.svg') if p.exists()).read_text('utf-8')
    svg, js = re.search(r'<svg\b.*</svg>', raw_svg, re.S)[0], (out / 'scene.js').read_text('utf-8')
    pos = json.loads((out / 'layout.json').read_text('utf-8'))
    bad = re.findall(r'<(?:style|script|image|foreignObject)|https?://(?!www\.w3\.org)|[a-z]+Gradient|<filter|setTimeout|setInterval|requestAnimationFrame|fetch\(|eval\(|innerHTML|import ', svg + js)
    ids = [i for i in re.findall(r'\bid="([^"]+)"', svg) if not i.startswith(sid + '-')]
    print('forbidden:', sorted(set(bad)), '| ids without prefix:', ids[:5])
    svg = re.sub(r'<\?xml.*?\?>|<!--.*?-->', '', svg, flags=re.S).strip()
    svg = re.sub(r'<svg\b', '<svg data-scene class="gm-art"', svg, count=1)
    step = lambda mark: next((i for i, a in enumerate(s['animation'], 1) if mark in a), len(s['animation']))
    def para(key, mark, inner, cls=''):
        p = pos[key]
        cls += ' gm-plate' if p.get('plate') and key != 'remember' else ''
        return f'    <p class="anim-step{cls}" data-step="{step(mark)}" style="--x:{p["x"]};--y:{max(p["y"], 256)};--w:{p["w"]}">{inner}</p>'
    # a value never breaks from its symbol: K = 3, r ≈ 0.76
    esc = lambda t: re.sub(r'(\S+ [=≈] \S+)', r'<span style="white-space:nowrap">\1</span>', html.escape(t, quote=False))
    words = [para(f'p{i}', f'[Text {i}]', esc(t)) for i, t in enumerate(s['text'], 1)]
    if s['remember']: words.append(para('remember', '[Remember]', '<strong>Remember</strong> ' + esc(s['remember']), ' pilot-remember'))
    page = next(p for p in (deck / 'slides').glob('*.html') if f'data-slide-id="{sid}"' in p.read_text('utf-8'))
    raw = page.read_text('utf-8')
    tag = re.sub(r' data-wide-scene=""', '', re.match(r'<article[^>]*>', raw)[0]).replace('class="child-slide pilot', 'class="child-slide pilot gm')
    top = re.search(r'  <div class="wayfinding-bar">.*?</h2>', raw, re.S)[0]
    page.write_text(tag + '\n' + top + '\n  <section class="gm-scene" data-panel aria-label="Animated example">\n' + svg + '\n  </section>\n  <div class="gm-text">\n' + '\n'.join(words) + '\n  </div>\n</article>\n', 'utf-8', newline='\n')
    (deck / f'js/bodies/{sid}.js').write_text(js, 'utf-8', newline='\n')
    css = deck / 'css/theme.css'; c = css.read_text('utf-8')
    if '/* gm scenes */' not in c: css.write_text(c + (HERE / 'gm.css').read_text('utf-8'), 'utf-8', newline='\n')
    print('applied', page.name)

brief() if cmd == 'brief' else apply(Path(sys.argv[3]))

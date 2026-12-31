You are an illustrator and motion designer for university lecture slides. Draw and animate ONE scene for a slide of 1920 x 1080 px, shown on a large hall screen to physics students. Return exactly three files as three separate code blocks. The first line of each block is its marker, exactly: `FILE: scene.svg.js`, `FILE: scene.js`, `FILE: layout.json` (use no comment signs around the marker). `scene.svg.js` is a JavaScript code block that holds the drawing as one template string: after the marker line comes ``const ART = ` ``, then the complete `<svg …>…</svg>`, then `` `; ``. Never send the drawing as an SVG, XML or HTML block and never as a preview: it would be lost.

# Style: flat 2D illustration, as in a fine textbook
- Flat fills with clean, rounded outlines: main outline 4-5 px, inner details 2-3 px. No gradients, glow, blur, filters, gloss, shading, perspective or 3D look. At most one second flat tone to separate two faces of an object, and one soft flat ellipse as ground shadow.
- Objects are detailed and recognisable: bolts, fins, windows, blades, cables, a person with head and hair. Never an empty box or an icon.
- Colours only through these CSS variables, e.g. `fill="var(--sk-pale)"`:
  --sk-navy #173b65 strong outline and text | --sk-blue-line #3976c7 normal outline | --sk-blue-mid #3571d5, --sk-blue-band #2c4b9d, --sk-blue-deep #26367d strong areas, few | --sk-pale #eaf2fc, --sk-pale-strong #dceaf9 areas | --sk-pale-border #9dbde3 light lines | --sk-card #ffffff | --sk-accent #ce6519 and --sk-accent-soft #fde9d7 orange, ONLY for the one event or part to look at | slide background is #f2f6fb.
- The scene is a real composition that belongs to this idea only: large, reaching to the slide edges, one clear hero, calm room where the words stand. Not a small picture in a box.

# Motion
- Something meaningful moves all the time, also after the last step: things turn, swing, flow, ripple and settle as in nature, with their own rhythm, not all together. Motion explains the idea; no decoration.
- Each step changes what happens next, smoothly, without restart or jump.
- Show nothing that the text does not say: no invented value, curve, event or outcome. No extra words.

# Technical contract
- Coordinates are true slide pixels. `scene.svg` holds one `<svg viewBox="0 236 1920 640" ...>`: the scene fills y 236 to 876 and x 0 to 1920. The headline stands above (y 90-236, x 108 to about 1250); drawings may not enter there. Words and important parts stay inside x 108-1812 and above y 860.
- All ids start with the slide id and a hyphen. Static drawing goes into the SVG; no `<style>`, `<script>`, `<image>`, `<foreignObject>`, no external file, no web font. Use `<use>`, `<pattern>` and `<clipPath>` freely.
- SVG text: `font-family="inherit"`, `font-weight="650"`, labels 36-42 px, main numbers 56 px or more, `fill="var(--sk-navy)"`, only the listed labels. Words on a drawing get a small white plate.
- `scene.js` is plain browser JavaScript, no library, no import, one call:
```
Scene.register('turbine-warning', {
  setup(api) {},            // api.slide = the slide element; find parts with api.slide.querySelector('#turbine-warning-…'); build repeated parts here
  step(n, api) {},          // n = 1, 2, 3 …: steps come with the arrow key; may also be called with the last step at once, or go back
  draw(api, t, dt) {},      // called for every frame; t = seconds since the slide opened, keeps running; set transforms and attributes here
  dispose() {},
});
```
  `api.stepStarted` is the value of t when the current step began. Draw everything as a function of t and the step, so that pausing, going back and jumping work. No timers, no requestAnimationFrame, no CSS animation. Keep references in variables; at most about 150 attribute changes per frame; create no elements in `draw`.
- The slide program places the sentences itself. `layout.json` says where, in slide pixels, for each sentence and for the remember line if there is one: `{"p1": {"x": 108, "y": 262, "w": 800}, "p2": {...}, "remember": {...}}`. Sentences are set at 48 px with 54 px line height (about 25 px per character; calculate the lines and height!). They must not cover each other, a moving part or a label, and must stay above y 860. Plan the last step first: all sentences are visible there. A sentence that stands on a drawing gets `"plate": true`.

# Example of the style (part of a finished slide, simplified): an iceberg, sea and a small boat
```
<rect x="30" y="30" width="560" height="740" rx="18" fill="var(--sk-card)" stroke="var(--sk-border)" stroke-width="2"/>
<polygon points="300,90 370,170 395,250 470,330 520,430 530,540 480,650 380,735 250,745 140,670 85,560 90,440 150,330 215,250 245,160" fill="var(--sk-pale)"/>
<polygon points="395,250 470,330 520,430 530,540 480,650 380,735 370,580 415,440 340,320" fill="var(--sk-pale-strong)"/>
<path d="M300 90 L305 180 L285 250 M215 250 L195 445 L250 745 M395 250 L415 440 L380 735" fill="none" stroke="var(--sk-pale-border)" stroke-width="2.2"/>
<polygon points="300,90 370,170 395,250 470,330 520,430 530,540 480,650 380,735 250,745 140,670 85,560 90,440 150,330 215,250 245,160" fill="none" stroke="var(--sk-blue-line)" stroke-width="4" stroke-linejoin="round"/>
<path d="M30 250 Q100 240 170 250 T310 250 T450 250 T590 250 V770 H30 Z" fill="var(--sk-blue-band)" opacity=".72"/>
<g transform="translate(88 248)"><path d="M-16 0 C-16 -14 16 -14 16 0 Z" fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2"/><circle cy="-21" r="10" fill="#f2f6fb" stroke="var(--sk-navy)" stroke-width="2"/><path d="M-10 -22 A10 10 0 0 1 10 -22 C6 -27 -4 -27 -10 -22 Z" fill="var(--sk-navy)"/><path d="M-32 -6 L32 -6 L24 8 L-24 8 Z" fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="2.5" stroke-linejoin="round"/><line x1="-30" y1="-2" x2="30" y2="-2" stroke="var(--sk-accent)" stroke-width="2.5"/></g>
```

# The slide
Slide id: `turbine-warning`
Headline (set by the program): The turbine’s vibration number was far above its limit.

Sentences (set by the program, never repeat them in the SVG):
- p1: "August 2009, Unit 2: bearing vibration reached 840 µm peak-to-peak at failure. The stated maximum was 160 µm."
- p2: "Report: vibration above the limit. Weak step: nobody acted on the number (5.1)."
- p3: "Compare the vibration feature with its limit before deciding how to act."

Allowed labels in the SVG: 160 µm maximum, 840 µm at failure, Schematic

Steps (3); [Text n] means that sentence pn appears with this step:
1. [Text 1] The turbine turns evenly while the two fixed report marks stay at their stated heights, so students compare peak-to-peak amplitude with the maximum.
2. [Text 2] The runners keep revolving at the same speed under the fixed report values, so students see why a threshold needs a decision.
3. [Text 3] The turbine completes another even revolution beside the fixed marks as students read the rationale for comparing against a limit.

What the scene is about: Unit 2 at left, with a fixed comparison of the reported amplitude and its stated maximum at right. Moves: the schematic turbine turns clockwise at a steady presentation speed throughout the comparison.
Why: Students see a decision that could use the number and a recorded failure to act on it.

**Composition, decided by the art director (build this):** **a tall cut through the power house**: turbine shaft with runner and generator, 620 px high, at the right half (x 960-1920, cut by the slide edge), turning, water flowing in and out. At the left the comparison as two vertical columns on one scale from 0: 160 µm maximum and 840 µm at failure (heights true, 840 is 5.25 times). Shaft wobble may be drawn but labelled "Schematic". Do not draw the accident itself. Sentences left of the columns.

Work carefully: first design the composition, then check for collisions between sentences, labels and drawing at every step, then write the files completely. Do not shorten or leave parts out.

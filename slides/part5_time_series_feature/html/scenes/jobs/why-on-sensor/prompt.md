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

# Minimum level (a slide below it is returned)
The level is set by finished slides of this lecture; yours must stand beside them without looking simpler.
- **Draw the objects yourself, part by part.** Those slides have 120-190 drawn shapes in 20-37 named groups, 20-25 KB of SVG and 10-20 KB of script. Below 100 shapes a scene looks like a sketch. This is a floor for care, not a number to fill: no invisible, repeated or random shapes.
- Every main object has at least three levels: silhouette, its real parts (joints, lids, pipes, sleeves, hinges), small details (bolts, seams, vents, laces). A person has a face, hair, neck, sleeves, hands, trousers, shoes and a natural posture. A machine shows how it works.
- Objects stand on something, are connected (cable, shaft, pipe, floor) and have believable proportions.
- At least three independent movements: the main one that explains the idea, its consequence, and a quiet one (breathing, flow, waves).
- What belongs to a later step is not visible before it, not even pale.
- Rejected before: a house outline with two fans as "power station", a box with a wheel as "satellite", people like signposts, a heart like a playing card.

# Technical contract
- Coordinates are true slide pixels. `scene.svg` holds one `<svg viewBox="0 236 1920 628" ...>`: the scene fills y 236 to 864 and x 0 to 1920. The headline stands above (y 90-236, x 108 to about 1250); drawings may not enter there. Words and important parts stay inside x 108-1812 and above y 850.
- All ids start with the slide id and a hyphen. Static drawing goes into the SVG; no `<style>`, `<script>`, `<image>`, `<foreignObject>`, no external file, no web font. Use `<use>`, `<pattern>` and `<clipPath>` freely.
- SVG text: `font-family="inherit"`, `font-weight="650"`, every label at least 40 px (house minimum, also units and captions), main numbers 56 px or more, `fill="var(--sk-navy)"`, only the listed labels. Words on a drawing get a small white plate.
- `scene.js` is plain browser JavaScript, no library, no import, one call:
```
Scene.register('why-on-sensor', {
  setup(api) {},            // api.slide = the slide element; find parts with api.slide.querySelector('#why-on-sensor-…'); build repeated parts here
  step(n, api) {},          // n = 1, 2, 3 …: steps come with the arrow key; may also be called with the last step at once, or go back
  draw(api, t, dt) {},      // called for every frame; t = seconds since the slide opened, keeps running; set transforms and attributes here
  dispose() {},
});
```
  `api.stepStarted` is the value of t when the current step began. Draw everything as a function of t and the step, so that pausing, going back and jumping work. No timers, no requestAnimationFrame, no CSS animation. Keep references in variables; at most about 150 attribute changes per frame; create no elements in `draw`.
- The slide program places the sentences itself. `layout.json` says where, in slide pixels, for each sentence and for the remember line if there is one: `{"p1": {"x": 108, "y": 262, "w": 800}, "p2": {...}, "remember": {...}}`. Sentences are set at 48 px with 54 px line height (about 25 px per character; calculate the lines and height!). They must not cover each other, a moving part or a label, and must stay above y 850. Plan the last step first: all sentences are visible there. A sentence that stands on a drawing gets `"plate": true`.

# Example of the drawing hand (part of a finished slide)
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
Slide id: `why-on-sensor`
Headline (set by the program): Why use features on a sensor? One chip can wake its host.

Sentences (set by the program, never repeat them in the drawing):
- p1: "An ST motion sensor calculates several window statistics inside the chip."
- p2: "A decision tree can wake the processor."
- p3: "A feature lets the sensor make a compact decision from a window."

Allowed labels in the drawing: Motion sensor, Decision tree, Host processor, Schematic

Steps (3); [Text n] means that sentence pn appears with this step:
1. [Text 1] The sensor rides the mount as the cursor crosses a schematic window, so students locate where the chip gets its samples.
2. [Text 2] The mount keeps oscillating while the block diagram shows the available route to the processor, so students see how a chip can act on a summary.
3. [Text 3] The trace continues as the mount moves, showing why a small decision can start close to the sensor.

What the scene is about: Schematic sensor board moving with a vibrating mount beside the fixed application-note diagram. Moves: the mount oscillates about its centre at a steady illustrative pace and an unscaled cursor advances right.
Why: The named device shows why small summaries are useful even when the whole record cannot move to a larger processor.

**Composition, decided by the art director (build this):** **A sensor chip cut open, huge, on a vibrating mount.** In the middle and right (x 640-1880, y 420-850) a circuit board is clamped on a machine mount with springs and bolts; the whole board oscillates evenly about its centre. On it a large motion sensor package with its lid cut away: inside a comb-like proof mass on springs that lags the motion a little, and next to it an etched branching tree with small nodes: 'Decision tree'. Copper tracks lead to a second larger chip with many pins, 'Host processor'; from step 2 a dashed route between them is highlighted as an available route, not as an alarm. Under the sentences at the left (x 108-590, y 640-840) an unscaled trace with a fixed window frame and a cursor. 'Motion sensor', 'Schematic'. No numbers. Sentences at the left and above the board.

Work carefully: first design the composition, then check for collisions between sentences, labels and drawing at every step, then write the files completely. Do not shorten or leave parts out.

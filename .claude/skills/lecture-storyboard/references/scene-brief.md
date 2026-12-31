<!-- Prompt for ONE scene, the same for every provider. scene.py fills REFERENCE, SLIDE, SLIDE-ID. No file reading, no house rules to look up: everything is in here. -->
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
Scene.register('SLIDE-ID', {
  setup(api) {},            // api.slide = the slide element; find parts with api.slide.querySelector('#SLIDE-ID-…'); build repeated parts here
  step(n, api) {},          // n = 1, 2, 3 …: steps come with the arrow key; may also be called with the last step at once, or go back
  draw(api, t, dt) {},      // called for every frame; t = seconds since the slide opened, keeps running; set transforms and attributes here
  dispose() {},
});
```
  `api.stepStarted` is the value of t when the current step began. Draw everything as a function of t and the step, so that pausing, going back and jumping work. No timers, no requestAnimationFrame, no CSS animation. Keep references in variables; at most about 150 attribute changes per frame; create no elements in `draw`.
- The slide program places the sentences itself. `layout.json` says where, in slide pixels, for each sentence and for the remember line if there is one: `{"p1": {"x": 108, "y": 262, "w": 800}, "p2": {...}, "remember": {...}}`. Sentences are set at 48 px with 54 px line height (about 25 px per character; calculate the lines and height!). They must not cover each other, a moving part or a label, and must stay above y 850. Plan the last step first: all sentences are visible there. A sentence that stands on a drawing gets `"plate": true`.

# Example of the drawing hand (part of a finished slide)
```
REFERENCE
```

# The slide
SLIDE

Work carefully: first design the composition, then check for collisions between sentences, labels and drawing at every step, then write the files completely. Do not shorten or leave parts out.

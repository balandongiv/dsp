# Drawing style of the Part 5 scenes: flat 2D

The lecturer: "for the animation, instead of 3d, use 2d style like in … part7_customer_needs … 828471". Pictures: `style_reference/`. Source (read only): `C:/Users/balan/IdeaProjects/physic_slide/slide_apid/part7_customer_needs/`, `slides/sld6_latent_needs_8284.html`, `css/bodies/latent-needs.css`.
This rule stands above any older sentence about shading, light, metal or water.

- **Flat shapes with a clean outline.** Rounded joins and caps, one main outline width in a scene (about 4 px at 1920x1080), inner detail lines about 2 px and lighter. Like a technical illustration in a textbook.
- **Plain fills only.** White, pale blue, mid blue, navy. At most one flat lighter or darker plane to separate two faces, as on the iceberg. **No gradient, highlight, gloss, blur, glow, texture, drop shadow, perspective or 3D look**; a flat ellipse on the ground is allowed.
- **Few colours:** the blues of the reference for everything, orange only for the event or the part that matters now, a quiet green rarely. Take the exact values from `latent-needs.css` into CSS variables of the deck.
- **Detailed and recognisable:** fins, bolts, windows, planks, a person with head and hair; never an empty box or an icon. Never stretch a drawing: one scale for x and y.
- **Side view or cross-section**, true in its mechanics: a bearing is circles and rings, a hammer is a head on a handle with a pivot, the sea is a flat blue area with a waved upper edge.
- **People** small and simple: round head, hair as one shape, plain body, clear pose.
- **State by filling:** things not yet active are outlines on white; they get their colour when they start to matter, like the house in the reference.
- **Charts in the same hand:** flat dots, stems and lines, light rules, white rounded name plates with a thin outline.
- Motion stays rich: flat does not mean still. Full canvas resolution, crisp edges.

## Palette of the reference (`shared/design-tokens.css` there)
```css
  --sk-navy: #173b65;           /* headings, strong text */
  --sk-blue: #075aa6;           /* links, SI pills, active controls */
  --sk-blue-mid: #3571d5;       /* band highlight, arrows */
  --sk-blue-line: #3976c7;      /* outline art */
  --sk-blue-band: #2c4b9d;      /* band blue, diagram fills */
  --sk-blue-deep: #26367d;      /* table header, band start */
  --sk-blue-select: #2463c6;    /* selected control, focus ring */
  --sk-pale: #eaf2fc;           /* pale-blue card */
  --sk-pale-2: #edf5fc;         /* readout strip */
  --sk-pale-strong: #dceaf9;    /* key concept / question card */
  --sk-pale-border: #9dbde3;
  --sk-border: #d5e0eb;         /* card border */
  --sk-border-control: #c5d6ea; /* button border */
  --sk-paper: #f2f6fb;          /* frame background */
  --sk-card: #ffffff;
  --sk-card-soft: #f7fafd;
  --sk-accent: #ce6519;         /* diagram accent, answer step */
  --sk-accent-soft: #fde9d7;
  --sk-accent-ink: #9a4a0e;
```
Outline art: `--sk-blue-line`; strong outline: `--sk-navy`; areas: `--sk-pale`, `--sk-pale-strong`, `--sk-blue-mid`, `--sk-blue-band`; event: `--sk-accent`.

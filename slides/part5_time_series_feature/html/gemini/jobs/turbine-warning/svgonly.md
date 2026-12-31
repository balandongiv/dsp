Draw one flat 2D textbook illustration as a single SVG file: a cut through a hydroelectric power house. Return one code block whose first line is exactly `FILE: scene.svg`.

Canvas: `<svg viewBox="0 236 1920 640">`. The drawing fills x 960 to 1920, y 236 to 876, and is cut by the right edge. Leave x 0 to 850 empty: text stands there.

Style: flat fills, rounded clean outlines 4-5 px, inner details 2-3 px. No gradients, filters, shading or 3D look. Colours only as CSS variables: var(--sk-navy) strong outline and text, var(--sk-blue-line) normal outline, var(--sk-blue-mid) and var(--sk-blue-band) strong areas, var(--sk-pale) and var(--sk-pale-strong) light areas, var(--sk-pale-border) thin lines, var(--sk-card) white, var(--sk-accent) orange only for the 840 column.

Content:
- Concrete walls and floor, generator on top, vertical shaft, runner with curved blades below in its casing, water inlet from the right, outlet at the bottom. Rich detail: bolts, ribs, cover plate, bearing.
- Left of it, x 870 to 1180, two vertical columns on one scale from 0 at y 800: the first 80 px high, the second 420 px high (true ratio 160 to 840).
- Labels, 38 px, font-family inherit, weight 650: "160 µm maximum", "840 µm at failure", "Schematic". No other words. Nothing may overlap.

Give these groups an id so that they can be animated: turbine-warning-generator-poles, turbine-warning-shaft, turbine-warning-runner-blades, turbine-warning-flow-in, turbine-warning-flow-out. No script, no style element, no external files.

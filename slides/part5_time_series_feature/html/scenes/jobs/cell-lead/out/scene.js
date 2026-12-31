Scene.register('cell-lead', (() => {
  const START = 112;
  const END = 1800;
  const SPEED = 248;
  const MARKED = 702;
  const DROP = 1330;
  const FADE = 46;
  const clamp = (value) => Math.max(0, Math.min(1, value));
  let parts;
  let step = 1;

  // Both wheel assemblies share the same hub, spokes, wheel arch and tire geometry.
  const WHEEL = `
<path d="M-93 17V-4A93 93 0 0 1 93 -4V17Z"
  fill="var(--sk-blue-band)" stroke="var(--sk-navy)" stroke-width="4" />
<circle cx="0" cy="0" r="81"
  fill="var(--sk-blue-deep)" stroke="var(--sk-navy)" stroke-width="5" />
<circle cx="0" cy="0" r="64"
  fill="var(--sk-blue-band)" stroke="var(--sk-blue-line)" stroke-width="3" />
<circle cx="0" cy="0" r="51"
  fill="var(--sk-pale-strong)" stroke="var(--sk-navy)" stroke-width="3" />
<circle cx="0" cy="0" r="42"
  fill="var(--sk-blue-line)" stroke="var(--sk-navy)" stroke-width="2" />
<path transform="rotate(0)" d="M-5 -12L-13 -39L0 -45L9 -39L7 -12Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
<path transform="rotate(60)" d="M-5 -12L-13 -39L0 -45L9 -39L7 -12Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
<path transform="rotate(120)" d="M-5 -12L-13 -39L0 -45L9 -39L7 -12Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
<path transform="rotate(180)" d="M-5 -12L-13 -39L0 -45L9 -39L7 -12Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
<path transform="rotate(240)" d="M-5 -12L-13 -39L0 -45L9 -39L7 -12Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
<path transform="rotate(300)" d="M-5 -12L-13 -39L0 -45L9 -39L7 -12Z"
  fill="var(--sk-card)" stroke="var(--sk-navy)" stroke-width="2" />
<circle cx="0" cy="0" r="16"
  fill="var(--sk-pale)" stroke="var(--sk-navy)" stroke-width="3" />
<circle transform="rotate(0)" cx="0" cy="-10" r="2.1"
  fill="var(--sk-navy)" stroke="none" />
<circle transform="rotate(72)" cx="0" cy="-10" r="2.1"
  fill="var(--sk-navy)" stroke="none" />
<circle transform="rotate(144)" cx="0" cy="-10" r="2.1"
  fill="var(--sk-navy)" stroke="none" />
<circle transform="rotate(216)" cx="0" cy="-10" r="2.1"
  fill="var(--sk-navy)" stroke="none" />
<circle transform="rotate(288)" cx="0" cy="-10" r="2.1"
  fill="var(--sk-navy)" stroke="none" />
<path d="M-64 31A71 71 0 0 0 47 54M-49 -53A72 72 0 0 1 32 -65"
  fill="none" stroke="var(--sk-blue-line)" stroke-width="2.5" />
`;

  function assembleWheels(slide) {
    const parser = new DOMParser();
    const wrapped = '<svg xmlns="http://www.w3.org/2000/svg">' + WHEEL + '</svg>';
    const document = parser.parseFromString(wrapped, 'image/svg+xml');
    for (const axle of ['rear', 'front']) {
      const mount = slide.querySelector('#cell-lead-' + axle + '-wheel');
      mount.replaceChildren(...Array.from(document.documentElement.children, (shape) => shape.cloneNode(true)));
    }
  }
  const FIRST_MODULES = `
<g id="cell-lead-cell-module-1" >
<rect x="550" y="681" width="55" height="34" rx="6"
  fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" />
<rect x="558" y="676" width="10" height="7" rx="2"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
<rect x="587" y="676" width="10" height="7" rx="2"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
<path d="M558 706h39"
  fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
<circle cx="563" cy="695" r="2"
  fill="var(--sk-blue-line)" stroke="none" />
<circle cx="592" cy="695" r="2"
  fill="var(--sk-blue-line)" stroke="none" />
</g>
<g id="cell-lead-cell-module-2" >
<rect x="613" y="681" width="55" height="34" rx="6"
  fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" />
<rect x="621" y="676" width="10" height="7" rx="2"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
<rect x="650" y="676" width="10" height="7" rx="2"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
<path d="M621 706h39"
  fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
<circle cx="626" cy="695" r="2"
  fill="var(--sk-blue-line)" stroke="none" />
<circle cx="655" cy="695" r="2"
  fill="var(--sk-blue-line)" stroke="none" />
</g>
<g id="cell-lead-cell-module-4" >
<rect x="739" y="681" width="55" height="34" rx="6"
  fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" />
<rect x="747" y="676" width="10" height="7" rx="2"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
<rect x="776" y="676" width="10" height="7" rx="2"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
<path d="M747 706h39"
  fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
<circle cx="752" cy="695" r="2"
  fill="var(--sk-blue-line)" stroke="none" />
<circle cx="781" cy="695" r="2"
  fill="var(--sk-blue-line)" stroke="none" />
</g>
<g id="cell-lead-cell-module-5" >
<rect x="802" y="681" width="55" height="34" rx="6"
  fill="var(--sk-pale)" stroke="var(--sk-blue-line)" stroke-width="3" />
<rect x="810" y="676" width="10" height="7" rx="2"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
<rect x="839" y="676" width="10" height="7" rx="2"
  fill="var(--sk-blue-mid)" stroke="var(--sk-navy)" stroke-width="2" />
<path d="M810 706h39"
  fill="none" stroke="var(--sk-pale-border)" stroke-width="2" />
<circle cx="815" cy="695" r="2"
  fill="var(--sk-blue-line)" stroke="none" />
<circle cx="844" cy="695" r="2"
  fill="var(--sk-blue-line)" stroke="none" />
</g>
`;

  function assemblePack(slide) {
    const parser = new DOMParser();
    const svg = '<svg xmlns="http://www.w3.org/2000/svg">' + FIRST_MODULES + '</svg>';
    const modules = Array.from(parser.parseFromString(svg, 'image/svg+xml').documentElement.children);
    slide.querySelector('#cell-lead-pack-start').replaceChildren(...modules.slice(0, 2));
    slide.querySelector('#cell-lead-pack-middle').replaceChildren(...modules.slice(2));
  }
  function pulse(ring, distance) {
    const progress = clamp(distance / 124);
    ring.firstElementChild.setAttribute('r', 12 + 18 * progress);
    ring.setAttribute('opacity', distance < 0 ? 0 : (1 - progress) ** 2);
  }

  return {
    setup(api) {
      assembleWheels(api.slide);
      assemblePack(api.slide);
      const names = ['cursor', 'interval', 'interval-trace', 'marked-ring', 'drop-ring'];
      parts = Object.fromEntries(names.map((name) => [name, api.slide.querySelector('#cell-lead-' + name)]));
      parts.hubs = ['rear', 'front'].map((axle) => {
        return api.slide.querySelector('#cell-lead-' + axle + '-cursor-hub');
      });
      step = 1;
    },

    step(n) {
      step = n;
    },

    draw(api, t) {
      const span = END - START;
      const progress = (t * SPEED + 68) % span;
      const x = START + progress;
      const alpha = clamp(Math.min(progress, span - progress) / FADE);
      parts.cursor.setAttribute('transform', 'translate(' + x + ' 825) scale(1 .63) translate(0 -825)');
      parts.cursor.setAttribute('opacity', alpha);

      // Wheel markings roll by arc length, independently of the milestone emphasis.
      const degrees = (progress / 7) * (180 / Math.PI);
      parts.hubs[0].setAttribute('transform', 'rotate(' + degrees + ' -18 824)');
      parts.hubs[1].setAttribute('transform', 'rotate(' + degrees + ' 23 824)');

      pulse(parts['marked-ring'], x - MARKED);
      pulse(parts['drop-ring'], x - DROP);

      // Reveal the reported interval while the same scan continues across step changes.
      const reveal = step >= 2 ? clamp((t - api.stepStarted) / 0.35) : 0;
      parts.interval.setAttribute('opacity', reveal);
      const distance = Math.max(0, Math.min(DROP - MARKED, x - MARKED));
      const trace = parts['interval-trace'];
      trace.firstElementChild.setAttribute('d', 'M' + MARKED + ' 811h' + distance);
      const tailFade = clamp((END - x) / 75);
      const traceOpacity = reveal * clamp(distance / 28) * tailFade;
      trace.setAttribute('opacity', traceOpacity);
    },

    dispose() {
      parts = null;
    },
  };
})());

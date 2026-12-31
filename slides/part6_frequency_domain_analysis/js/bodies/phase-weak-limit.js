// composition: Twin dials compare steady and wandering directions above unequal stems.
(() => {
  'use strict';
  const d = DspKit;
  const direction = n => 2.3 + 2.8 * Math.sin(n * 4.73 + Math.sin(n * 7.13));
  Scene.register('phase-weak-limit', {
    draw({surface: s, stage, since}, t) {
      const {w, h, label: L, ctx: c} = s;
      const {line, dot, tag, ramp, mix} = SpectrumDrawing(s, t, since);
      const base = h - 2.35 * L;
      const r = Math.min(w * .215, (base - 2.2 * L) * .34);
      const v = 2.2 * L + r;
      const gap = base - v - r;
      const turn = stage === 2 ? since / 1.45 : 0;
      const n = Math.floor(turn);
      const noise = mix(direction(n), direction(n + 1), d.ease((turn - n) * 2.9));
      const start = stage === 1 ? ramp(0, .8) : 1;
      tag('Schematic', w / 2, L);
      line(L, base, w - L, base, s.ink, .07);
      for (let i = 0; i < 2; i++) {
        const u = w * (.25 + .5 * i);
        const color = i ? s.grey : s.blue;
        const jitter = stage === 2 ? .06 * Math.sin(t * 5) : 0;
        const top = base - gap * (i ? .32 + jitter : .94);
        const a = start * (i ? noise : .65);
        line(u, base, u, top, color, .23);
        dot(u, top, color, .14);
        const scan = (1 - Math.cos(t * 2.4)) / 2;
        dot(u, mix(base, top, scan), s.card, .075);
        c.fillStyle = s.card;
        c.strokeStyle = s.line;
        c.lineWidth = L * .07;
        c.beginPath();
        c.arc(u, v, r, 0, 2 * Math.PI);
        c.fill();
        c.stroke();
        for (let k = 0; k < 12; k++) {
          const dx = r * Math.cos(k * Math.PI / 6);
          const dy = r * Math.sin(k * Math.PI / 6);
          line(u + dx * .91, v + dy * .91, u + dx, v + dy, s.line, .06);
        }
        line(u, v, u + r * .83 * Math.sin(a), v - r * .83 * Math.cos(a), color, .17);
        dot(u, v, color, .21);
        tag(i ? 'Noise-only line' : 'Clear component', u, h - L, color);
      }
    },
  });
})();

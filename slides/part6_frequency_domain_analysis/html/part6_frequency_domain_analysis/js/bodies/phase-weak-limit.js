// composition: Unequal stems support two hands with different angular stability.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('phase-weak-limit', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      tag('Schematic', w / 2, L);
      const r = Math.min(w * .16, h * .2);
      const base = h - 2.6 * L;
      const v = h * .33;
      for (let i = 0; i < 2; i++) {
        const u = w * (.25 + .5 * i);
        const color = i ? s.grey : s.blue;
        const top = mix(base, v + r, i ? .16 : 1);
        const phase = stage === 2 ? since / 1.6 : 0;
        const next = Math.floor(phase) + d.ease(phase % 1 * 3.2);
        const a = ramp(0, .8) * (i ? 2.3 + next * 2.4 : .65);
        line(u, base, u, top, color, .23, i ? d.DASH : []);
        dot(u, top, color);
        const c = s.ctx;
        c.strokeStyle = s.line;
        c.fillStyle = s.card;
        c.beginPath();
        c.arc(u, v, r, 0, 2 * Math.PI);
        c.fill();
        c.stroke();
        line(u, v, u + r * Math.sin(a), v - r * Math.cos(a), color, .17);
        dot(u, v, color, .19 + .06 * Math.sin(t * 3));
        tag(i ? 'Noise-only line' : 'Clear component', u, h - L, color);
      }
    },
  });
})();

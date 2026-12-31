// composition: Paired rotating references project onto four shared sample positions.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('read-phase-spectrum', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const lists = [d.Records.B.samples[0], d.Records.B.samples[2]];
      const r = Math.min(h * .105, w * .11);
      const p = d.loop(t, 2) / 2;
      const q = stage > 1 ? ramp() : 0;
      tag('Same amplitude', w / 2, L);
      tag('Starting angle (°)', w / 2, h * .23);
      tag('Sample index', w * .72, h - L);
      tag('Slowed playback', w * .22, h - L);
      const x = i => w * (.46 + .15 * i);
      for (let j = 0; j < 2; j++) {
        const u = w * (.25 + j * .5);
        const offset = -j * Math.PI / 2 * q;
        const angle = offset + p * Math.PI * 2;
        const dash = j ? d.DASH : [];
        const v = h * .41;
        const a = u + r * Math.sin(angle);
        const b = v - r * Math.cos(angle);
        const c = s.ctx;
        c.strokeStyle = s.edge;
        c.beginPath();
        c.arc(u, v, r, 0, Math.PI * 2);
        c.stroke();
        line(u, v, a, b, s.blue, .14, dash);
        dot(a, b, s.blue);
        const lift = stage === 3 ? ramp() : 0;
        tag(Math.round(offset * 180 / Math.PI), u, mix(h * .61, h * .11, lift), s.blue);
        const base = h - 4.2 * L;
        const stem = w * (.15 + j * .09);
        line(stem, base, stem, base - r * ramp(), s.blue, .15, dash);
        dot(stem, base - r * ramp(), s.blue);
        if (stage === 1) continue;
        for (let i = 0; i < 4; i++) {
          const value = mix(lists[0][i], lists[j][i], q);
          const y = base - value * L * .88;
          const pos = x(i) + (j - .5) * L * .55;
          line(pos, base, pos, y, s.blue, .12, dash);
          dot(pos, y, s.blue, i === Math.floor(p * 4) ? .28 : .13);
          if (!j) tag(i, x(i), h - 2.35 * L);
        }
      }
    },
  });
})();

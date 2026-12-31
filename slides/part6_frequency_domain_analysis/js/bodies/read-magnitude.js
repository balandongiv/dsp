// composition: Parallel wave records transfer their crest spans to a shared spectrum.
(() => {
  const d = DspKit;
  const A = d.Records.A;
  const parts = A.parts.map(fn => {
    const values = d.amplitude(d.sample(fn, A.fs, A.seconds), A.fs).values;
    const peak = Math.max(...values);
    return {fn, a: Math.round(peak), f: values.indexOf(peak) / A.seconds};
  });

  Scene.register('read-magnitude', {
    draw({surface: s, stage, since}, t) {
      const {w, h, label: L, ctx: c} = s;
      const {line, dot, mix, ramp} = SpectrumDrawing(s, t, since);
      const box = {x: L * .4, y: L * .4, w: w - .8 * L, h: h - .8 * L};
      d.card(s, box);
      const label = (text, x, y, color = s.ink) => d.label(s, box, String(text), x, y, {color});
      const bottom = h - 3.5 * L;
      const top = 7.1 * L;
      const x = f => 3 * L + (w - 4.6 * L) * f / 10;
      const y = a => bottom - a * (bottom - top) / 2;
      const p = d.loop(t, 2) / 2;
      const q = stage === 2 ? ramp(0, 1.2) : 0;
      label('Slowed playback', w / 2, 1.1 * L);
      if (q === 0 || q === 1) label('Amplitude (units)', w / 2, 5.95 * L);
      label('Frequency (Hz)', w / 2, h - L);
      for (const a of [0, 1, 2]) {
        line(x(0), y(a), x(10), y(a), a ? s.grid : s.ink);
        label(a, 1.7 * L, y(a));
      }
      line(x(0), top, x(0), bottom, s.ink);
      for (const f of [0, 3, 5, 8, 10]) {
        line(x(f), bottom, x(f), bottom + .2 * L);
        label(f, x(f), bottom + 1.1 * L);
      }
      parts.forEach(({fn, a, f}, i) => {
        const color = i ? s.orange : s.blue;
        const center = 3.55 * L;
        const height = 1.5 * L;
        const left = i * w / 2 + 1.4 * L;
        const width = w / 2 - 2.8 * L;
        const point = u => [left + width * u, center - height * fn(A.seconds * u) / a];
        line(left, center, left + width, center, s.grid);
        for (const limit of [1, p]) {
          c.save();
          c.globalAlpha = limit === 1 ? .26 : 1;
          c.strokeStyle = color;
          c.lineWidth = .12 * L;
          if (i) c.setLineDash([.28 * L, .12 * L]);
          c.beginPath();
          for (let k = 0; k <= Math.ceil(240 * limit); k++) {
            c.lineTo(...point(Math.min(limit, k / 240)));
          }
          c.stroke();
          c.restore();
        }
        dot(...point(p), color);
        const u = mix(left, x(f), q);
        const v = mix(center, bottom, q);
        const tip = mix(center - height, y(a), q);
        line(u, v, u, tip, color, .16, i ? d.DASH : []);
        dot(u, tip, color);
        if (q === 1) label(a, u + L, tip, color);
      });
    },
  });
})();

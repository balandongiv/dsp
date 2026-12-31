// composition: Three successive spans lead to a third-harmonic fraction.
(() => {
  const {d, graph, wave, stem, text, move, line} = G61;
  const fs = 1000;
  const base = 60;
  const fn = d.mix(d.tone(base), d.tone(3 * base, 0.5));
  const spec = d.amplitude(d.sample(fn, fs, 1), fs);
  const a = spec.values[base];
  const b = spec.values[3 * base];
  Scene.register('current-third', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const y = 2.1 * l;
      text(s, 'Slowed playback', s.w / 2, 0.65 * l);
      wave(s, l, y, s.w - 2 * l, 0.68 * l, fn, (t % 3) / 3, s.blue, [], fs);
      const g = graph(s, {x: l / 2, y: 3.4 * l, w: s.w - l, h: s.h - 7 * l}, 200, 1,
        [0, 60, 120, 180], 'Frequency (Hz)', 'Peak current (A)');
      const foot = s.h - 1.9 * l;
      const x = s.w / 2;
      for (let i = 0; i < 3; i++) {
        const p = stage === 2 ? 1 : d.stagger(since, i, 0.65, 0.6);
        const start = g.X(i * base);
        const end = g.X((i + p) * base);
        const level = g.Y(0) - 0.4 * l;
        line(s, [[start, level - 0.25 * l], [start, level], [end, level], [end, level - 0.25 * l]],
          i === 2 ? s.purple : s.blue);
      }
      text(s, 'Base', g.X(base), foot, s.blue);
      text(s, 'Third', g.X(3 * base), foot, s.purple);
      if (stage === 1) return;
      const p = d.ramp(since, 0, 0.8);
      stem(s, g, base, a * p, s.blue);
      stem(s, g, 3 * base, b * p, s.purple, 2);
      if (p < 1) return;
      const q = d.ramp(since, 0.8, 1);
      move(s, b.toFixed(1), g.X(3 * base), g.Y(b), x, foot - 0.7 * l, q, s.purple);
      move(s, a.toFixed(0), g.X(base), g.Y(a), x, foot + 0.7 * l, q, s.blue);
      if (q === 1) {
        line(s, [[x - l, foot], [x + l, foot]], s.ink);
        move(s, Math.round(100 * b / a) + '%', x + 2.5 * l, foot, g.X(3 * base), foot + 1.1 * l,
          d.ramp(since, 2, 0.8), s.purple);
      }
    },
  });
})();

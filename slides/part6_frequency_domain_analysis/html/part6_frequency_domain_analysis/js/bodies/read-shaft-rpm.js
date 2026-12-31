// composition: A spinning coupling feeds a frequency ruler and a conversion strip.
(() => {
  const {d, rate, heights, text, graph, stem, wheel, band, move, line} = G61;
  Scene.register('read-shaft-rpm', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const r = Math.min(s.h * 0.1, (s.h - 12 * l) / 2);
      const y = r + l;
      wheel(s, 1.2 * r, y, r, t % 1, p => Math.cos(2 * Math.PI * p), s.w - 2.5 * r - l);
      const top = y + r + 1.55 * l;
      if (stage === 1 || since < 2) text(s, 'Slowed playback', s.w / 2, top - l);
      const g = graph(s, {x: l / 2, y: top, w: s.w - l, h: s.h - top - 2.7 * l}, 80, 1,
        [0, 25, 50, 75], 'Frequency (Hz)', 'Amplitude (units)');
      const p = stage === 1 ? d.ramp(since, 1.7, 0.7) : 1;
      const colors = [s.blue, s.orange, s.purple];
      heights.forEach((a, k) => {
        const f = rate * (k + 1);
        const growth = stage === 1 ? d.stagger(since, k, 0.5, 0.6) : 1;
        stem(s, g, f, a * growth, colors[k], k);
        const b = g.Y(0) - 0.45 * l;
        line(s, [[g.X(f - rate), b - 0.2 * l], [g.X(f - rate), b], [g.X(f), b],
          [g.X(f), b - 0.2 * l]], s.steel, 0.06);
      });
      band(s, g, rate * p, 0.5 * l, s.mid);
      const foot = s.h - 1.35 * l;
      if (stage === 1) {
        text(s, 'Shaft candidate', s.w / 2, foot);
        return;
      }
      const x = s.w / 2;
      move(s, rate + ' Hz', g.X(rate), g.Y(1), x - 6.5 * l, foot, d.ramp(since, 0, 0.8), s.blue);
      if (since >= 0.8) text(s, '× 60 s/min', x - 1.4 * l, foot);
      if (since >= 1.4) {
        move(s, '= ' + (rate * 60).toLocaleString('en-US') + ' rpm', x + 5 * l, foot,
          s.w / 2, top - l, d.ramp(since, 2, 1), s.deep);
      }
    },
  });
})();

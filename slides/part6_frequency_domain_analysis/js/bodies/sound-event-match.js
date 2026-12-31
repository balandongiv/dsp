// composition: A spectral scan delivers a selected frequency to a review tray.
(() => {
  const {d, graph, line, stem, text, band, move} = G61;
  const r = d.Records.L;
  const spec = d.amplitude(r.samples, r.fs);
  Scene.register('sound-event-match', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const g = graph(s, {x: l / 2, y: l / 2, w: s.w - l, h: s.h - 4 * l}, 25, 1,
        [0, 5, 10, 15, 20, 25], 'Frequency (Hz)', 'Amplitude (units)');
      const p = stage === 1 ? Math.min(1, since / 2) : 1;
      spec.freqs.forEach((f, i) => {
        if (f > 25 * p) return;
        if (f === 5 || f === 20) {
          stem(s, g, f, spec.values[i], f === 5 ? s.blue : s.orange, f === 20 ? 1 : 0);
        } else {
          line(s, [[g.X(f), g.Y(0)], [g.X(f), g.Y(spec.values[i])]], s.steel, 0.1);
        }
      });
      const scan = stage === 1 ? 25 * (since % 2) / 2 : 25 - 5 * d.ramp(since, 0, 0.6);
      line(s, [[g.X(scan), g.Y(0)], [g.X(scan), g.Y(1)]], s.mid, 0.07, d.DASH);
      const y = s.h - 1.8 * l;
      d.card(s, {x: s.w / 2 - 6 * l, y: y - l, w: 12 * l, h: 2 * l});
      text(s, 'Review band', s.w / 2 - 2 * l, y);
      const drop = stage === 1 ? d.ramp(since, 2, 0.7) : 1;
      if (drop) {
        const h = g.Y(1) + (1 - drop) * (g.Y(0) - g.Y(1));
        band(s, {...g, Y: a => a ? h : g.Y(0)}, 20, (g.X(1) - g.X(0)) * 0.8, s.orange);
      }
      if (stage === 2) {
        move(s, '20 Hz', g.X(20), g.Y(1), s.w / 2 + 3.4 * l, y, d.ramp(since, 0.7, 1), s.orange);
        const x = g.X(20);
        line(s, [[x, g.Y(0)], [x, g.Y(1) + (g.Y(0) - g.Y(1)) * (t % 2) / 2]], s.deep, 0.06, d.DASH);
      }
    },
  });
})();

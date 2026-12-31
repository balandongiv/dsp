// composition: Background stems sort into a miniature staircase beside the recording.
(() => {
  const d = DspKit;
  const g = G42;
  const record = g.noise(1);
  Scene.register('noise-floor', {
    draw({surface: s, stage, since}, t) {
      const [b] = g.frame(s);
      const l = s.label;
      const age = stage === 1 ? since : since + 2.8;
      const a = g.noisePlot(s, b, record, t, age, 2, false);
      if (stage === 1) return;
      const width = b.w * 0.3;
      const left = b.x + b.w - width - l;
      const base = b.y + 2.2 * l;
      const box = {x: left, y: b.y + 0.3 * l, w: width, h: 2.1 * l};
      d.card(s, box);
      const p = d.ramp(since, 0, 1.3);
      const n = record.others.length;
      const sorted = record.others.map((v, i) => ({
        x: left + width * (i * p / n + v.x / 100 * (1 - p)),
        y: base - v.y * l * 9,
      }));
      for (const v of sorted) g.line(s, v.x, base, v.x, v.y, 'grey');
      if (p < 1) return;
      const y = a.Y(record.median);
      g.dot(s, left + width / 2, base - record.median * l * 9, 'orange');
      const travel = d.ramp(since, 1.3, 1.1);
      g.line(s, a.X(100 * (1 - travel)), y, a.X(100), y, 'deep', true);
      d.label(s, b, 'Typical background', b.x + b.w - l, b.y + 2.8 * l, {align: 'right'});
    },
  });
})();

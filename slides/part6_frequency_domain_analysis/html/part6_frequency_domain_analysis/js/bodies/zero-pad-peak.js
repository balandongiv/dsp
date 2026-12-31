// composition: A sample rail extends with zero dots above a fixed peak.
(() => {
  const d = DspKit;
  const g = G42;
  const r = d.Records.I;
  const guide = g.points(r.samples, r.fs, 9, 12, 20000);
  const grid = g.points(r.samples, r.fs, 9, 12, r.pad);
  Scene.register('zero-pad-peak', {
    draw({surface: s, stage, since}, t) {
      const [b] = g.frame(s);
      const l = s.label;
      const a = g.plot(s, b, 4 * l, [9, 10, 11, 12], 1);
      const left = b.x + l;
      const width = b.w - 2 * l;
      const x = i => left + width * i / r.pad;
      const y = b.y + 1.95 * l;
      const n = r.samples.length;
      const end = stage === 1 ? n : r.pad;
      const cursor = d.loop(t, 2) / 2 * end;
      const count = stage === 1 ? n * d.ramp(since, 0, 2) : n + (end - n) * d.ramp(since, 0, 2);
      d.label(s, b, 'Measured samples', left, b.y + 0.65 * l, {align: 'left', color: 'blue'});
      if (stage === 2) {
        d.label(s, b, 'Appended zeros', x(end), b.y + 0.65 * l, {align: 'right', color: 'grey'});
      }
      g.line(s, left, y, x(r.pad), y, 'edge');
      for (let i = 0; i < count; i++) {
        g.dot(s, x(i), y - (r.samples[i] || 0) * l * 0.72, i < n ? 'blue' : 'grey', 0.065);
      }
      g.line(s, x(cursor), y - l, x(cursor), y + l, 'orange', true);
      for (let i = 0; i <= 4; i++) d.label(s, b, i + ' s', x(i * r.fs), y + 1.4 * l);
      d.curve(s, a, guide, {color: 'grey'});
      for (const v of grid) {
        const original = Number.isInteger(v.x);
        if (!original && stage === 1) continue;
        const p = original && stage === 2 ? 1 : d.ramp(since, 2, 0.75);
        if (p) g.dot(s, a.X(v.x), a.Y(v.y * p), original ? 'blue' : 'deep');
      }
    },
  });
})();

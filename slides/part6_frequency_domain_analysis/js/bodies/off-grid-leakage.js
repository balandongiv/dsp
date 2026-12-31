// composition: A shifting frequency pointer redistributes stems beneath a rolling sine record.
(() => {
  const d = DspKit;
  const g = G42;
  const e = d.Records.E;
  const records = e.frequencies.map(f => {
    const samples = e.samples(f);
    return {samples, bins: g.points(samples, e.fs, 6, 16)};
  });

  g.choice('off-grid-leakage', 'Tone', e.frequencies.map(f => f + ' Hz'), (s, t, age, i) => {
    const [b] = g.frame(s);
    const l = s.label;
    const p = d.loop(t, 3) / 3;
    const r = records[i];
    const a = g.plot(s, b, 3.7 * l, [6, 8, 10, 12, 14, 16], 1);
    const move = d.ramp(age, 0, 0.9);
    const frequency = e.frequencies[1 - i] * (1 - move) + e.frequencies[i] * move;
    const x = a.X(frequency);
    g.strip(s, b, r.samples, p, 'blue', 1.6);
    d.label(s, b, 'Slowed playback', b.x + l, b.y + 2.75 * l, {align: 'left'});
    d.label(s, b, 'True tone', x + 2.6 * l, b.y + 2.75 * l, {color: 'orange'});
    g.line(s, x, a.Y(0), x, a.Y(1), 'orange', true);
    if (i) g.line(s, a.X(10), a.Y(0), a.X(10), a.Y(1), 'grey', true);
    const bins = r.bins.map((v, j) => ({
      x: v.x,
      y: v.y * move + records[1 - i].bins[j].y * (1 - move),
    }));
    d.stems(s, a, bins.filter(v => v.y > 1e-8));
  });
})();


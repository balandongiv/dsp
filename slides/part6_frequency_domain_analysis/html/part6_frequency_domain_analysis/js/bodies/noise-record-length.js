// composition: A shared frequency field redraws three nested captures beneath a moving pen.
(() => {
  const d = DspKit;
  const g = G42;
  const lengths = d.Records.J.durations;
  const records = lengths.map(g.noise);
  g.choice('noise-record-length', 'Duration', lengths.map(n => n + ' s'), (s, t, age, i, stage, manual) => {
    const [b] = g.frame(s);
    const next = stage === 2 && !manual && age >= 4.8;
    const record = records[next ? 2 : i];
    const a = g.noisePlot(s, b, record, t, next ? age - 4.8 : age, 3, true);
    const l = s.label;
    d.label(s, b, '25 Hz', b.x + b.w - l, b.y + 2.8 * l, {align: 'right', color: 'blue'});
    g.line(s, a.X(25), a.Y(0.22), a.X(25), a.Y(record.bins.find(v => v.x === 25).y), 'blue', true);
  });
})();

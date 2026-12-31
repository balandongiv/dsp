// composition: Three recording lengths grow aligned peak outlines beneath paired travelling tips.
(() => {
  const d = DspKit;
  const g = G42;
  const {H, E} = d.Records;
  const lengths = H.durations.filter(n => n !== 1);
  const records = lengths.map(n => {
    const samples = H.samples(n);
    const a = E.samples(10);
    const first = samples.map((_, i) => a[i % a.length]);
    return {
      first,
      second: samples.map((v, i) => v - first[i]),
      guide: g.points(samples, H.fs, 8, 13, H.pad),
      grid: g.points(samples, H.fs, 8, 13),
    };
  });

  g.choice('separate-ten-eleven', 'Duration', lengths.map(n => n + ' s'), (s, t, age, index, stage, manual) => {
    const l = s.label;
    const narrow = s.w < 24 * l;
    const boxes = g.frame(s, 3, narrow ? 1.2 * l : 0);
    const full = {x: 0, y: 0, w: s.w, h: s.h};
    if (narrow) {
      d.label(s, full, 'Amplitude (units)', s.w / 2, l);
      d.label(s, full, 'Frequency (Hz)', s.w / 2, s.h - l);
    }
    const selected = stage === 2 && !manual && age >= 2.8 ? 2 : index;
    boxes.forEach((b, i) => {
      const r = records[i];
      const start = manual ? (i === index ? age : 10) : stage === 1 ? age : i === 0 ? 10 : age - (i - 1) * 2.8;
      const visible = i === 0 || stage === 2 || i <= index;
      const p = d.loop(t, 2) / 2;
      const h = narrow ? 0.65 : 2;
      const chart = g.plot(s, b, (h + 0.55) * l, [8, 10, 11, 13], 1.5, !narrow);
      if (i === selected) {
        g.line(s, b.x + l * 0.4, b.y + l * 0.2, b.x + b.w - l * 0.4, b.y + l * 0.2, 'mid');
      }
      if (!visible || start < 0) return;
      const tip = start < 2 ? start / 2 : p;
      const inset = {...b, w: b.w - 3.4 * l};
      d.label(s, b, lengths[i] + ' s', b.x + b.w - 1.8 * l, b.y + l * (0.5 + h / 2));
      const strip = g.strip(s, inset, r.first, tip, 'blue', h);
      d.trace(s, strip, r.second, r.second.length, {color: 'purple', dash: d.DASH, alpha: 0.22, tip: false});
      d.trace(s, strip, r.second, tip * r.second.length, {color: 'purple', dash: d.DASH});
      const growth = d.ramp(start, 2, 0.8);
      if (!growth) return;
      d.curve(s, chart, r.guide.map(a => ({x: a.x, y: a.y * growth})), {color: 'blue'});
      for (const a of r.grid) g.dot(s, chart.X(a.x), chart.Y(a.y * growth), 'deep');
    });
  });
})();

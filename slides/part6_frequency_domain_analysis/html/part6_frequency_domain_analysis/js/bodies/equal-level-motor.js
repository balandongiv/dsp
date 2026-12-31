// composition: Twin shaft recordings above equal power badges and unequal spectra.
(() => {
  const {d, rate, power, heights, graph, text, wheel, stem} = G61;
  const base = Math.sqrt(2 * power);
  Scene.register('equal-level-motor', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const w = (s.w - 1.5 * l) / 2;
      const r = Math.min(Math.min(s.h * 0.095, (s.h - 12 * l) / 2), w * 0.16);
      const colors = [s.blue, s.orange, s.purple];
      text(s, 'Slowed playback', s.w / 2, l);
      for (let i = 0; i < stage; i++) {
        const x = l / 2 + i * (w + l / 2);
        const y = 2 * l + r;
        const values = i ? heights : [base];
        wheel(s, x + r, y, r, t % 1, p => values.reduce((a, v, k) =>
          a + v * Math.cos(2 * Math.PI * (k + 1) * p), 0) / 1.7, w - 2.5 * r);
        const top = y + r + 2.95 * l;
        text(s, i ? 'Comparison' : 'Baseline', x + w / 2, top - 2.12 * l);
        const g = graph(s, {x, y: top, w, h: s.h - top - l / 2}, 80, 1.2, [0, 25, 50, 75],
          'Frequency (Hz)', 'Amplitude (units)');
        const p = i + 1 === stage ? d.ramp(since, 1, 0.8) : 1;
        values.forEach((a, k) => stem(s, g, rate * (k + 1), a * p, colors[k], k));
        if (p === 1) d.plate(s, power.toFixed(3) + ' units²', x + w / 2, top - 0.82 * l);
      }
    },
  });
})();

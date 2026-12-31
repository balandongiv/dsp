// composition: Two descending height tokens fill fixed slots beneath a shared spectrum.
(() => {
  const {d, graph, wave, stem, text, move} = G61;
  const a = d.Records.A;
  const spec = d.amplitude(a.samples, a.fs);
  const values = [3, 8].map(f => Math.round(spec.values[spec.freqs.indexOf(f)]));
  Scene.register('feature-two-heights', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const y = 1.9 * l;
      const h = Math.min(0.85 * l, s.h * 0.09);
      const top = y + h + 0.4 * l;
      const colors = [s.blue, s.orange];
      text(s, 'Slowed playback', s.w / 2, 0.65 * l);
      const gain = stage === 1 ? 1 : 1 - d.ramp(since, 0, 0.7);
      a.parts.forEach((fn, k) => {
        if (!k || gain) wave(s, l, y, s.w - 2 * l, h / 2, p => fn(p) * (k ? gain : 1),
          (t % 3) / 3, colors[k], k ? d.DASH : []);
      });
      const g = graph(s, {x: l / 2, y: top, w: s.w - l, h: s.h - top - 3.6 * l}, 10, 2,
        [0, 3, 8, 10], 'Frequency (Hz)', 'Amplitude (units)');
      const p = stage === 1 ? d.ramp(since, 3, 0.7) : 1;
      const q = stage === 1 ? d.ramp(since, 3.7, 0.9) : 1;
      text(s, 'Feature vector', s.w / 2, s.h - 2.95 * l);
      [3, 8].forEach((f, k) => {
        const x = g.X(f);
        const v = values[k] * (k ? gain : 1);
        const foot = s.h - 1.2 * l;
        const w = 7.1 * l;
        d.card(s, {x: x - w / 2, y: foot - l, w, h: 2 * l});
        text(s, f + ' Hz height', x, foot - 0.45 * l, colors[k]);
        stem(s, g, f, v * p, colors[k], k);
        if (p === 1) move(s, Math.round(v), x, g.Y(v), x, foot + 0.48 * l, q, colors[k]);
      });
    },
  });
})();

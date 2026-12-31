// composition: A shrinking oscillator writes a trace above its spreading frequency peak.
(() => {
  const {d, rate, graph, line, dot, text, move} = G61;
  const fs = 1000;
  const samples = d.sample(t => Math.exp(-2 * t) * Math.cos(2 * Math.PI * rate * t), fs, 2);
  const spec = d.amplitude(samples, fs);
  const peak = spec.freqs[spec.values.indexOf(Math.max(...spec.values))];
  Scene.register('robot-review-peak', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const wide = s.w > 18 * l;
      const h = (s.h - 2.5 * l) / (wide ? 1 : 2);
      const w = s.w / (wide ? 2 : 1);
      const offset = wide ? w : 0;
      const row = wide ? l / 2 : h + l;
      const x = wide ? 2.7 * l : 3.6 * l;
      const g = graph(s, {x, y: l / 2, w: w - x - l / 2, h}, 2, 1,
        wide ? [0, 1, 2] : [0, 0.5, 1, 1.5, 2], 'Time (s)', 'Reading (units)', true);
      const p = Math.floor(((stage === 1 ? since : t) % 4) / 4 * samples.length);
      const path = Array.from(samples, (v, i) => [g.X(i / fs), g.Y(v)]);
      line(s, path, s.edge);
      line(s, path.slice(0, p + 1), s.blue, 0.14);
      dot(s, ...path[p], s.orange);
      const cx = x / 2;
      const y = g.Y(samples[p]);
      line(s, [[cx, y], path[p]], s.steel, 0.06, d.DASH);
      line(s, [[cx, g.Y(1)], [cx, g.Y(-1)]], s.line, 0.08);
      d.card(s, {x: cx - l, y: y - l / 2, w: 2 * l, h: l}, {fill: 'pale', line: 'line'});
      dot(s, cx, y, s.orange);
      line(s, [[g.X(0), g.Y(1)], [g.X(0), g.Y(-1)]], s.deep, 0.14);
      text(s, 'Slowed playback', s.w / 2, s.h - l);
      if (stage === 1) return;
      const f = graph(s, {x: offset + l / 2, y: row, w: w - l, h}, 80, 0.3,
        [0, 25, 50, 75], 'Frequency (Hz)', 'Amplitude (units)');
      const q = Math.min(1, since / 2);
      const points = Array.from(spec.freqs.slice(0, 161), (v, i) => [f.X(v), f.Y(spec.values[i])]);
      line(s, points.slice(0, Math.floor(160 * q) + 1), s.blue, 0.16);
      if (q === 1) {
        line(s, [[f.X(peak), f.Y(0)], [f.X(peak), f.Y(spec.values[peak * 2])]], s.orange, 0.08, d.DASH);
        move(s, peak + ' Hz', f.X(peak), f.Y(0) - l, s.w - 2.5 * l, f.Y(0.3) + l,
          d.ramp(since, 2, 1), s.orange);
      }
    },
  });
})();

// composition: Two power tiles settle into a quotient above a logarithmic ruler.
(() => {
  const d = DspKit;
  const g = G42;
  const j = d.Records.J;
  const signal = 0.2 ** 2 / 2;
  const noise = j.noiseDensity * j.fs / 2;
  const ratio = signal / noise;
  const db = value => 10 * Math.log10(value);

  Scene.register('part-four-power-ratio', {
    draw({surface: s, stage, since}, t) {
      const [b] = g.frame(s);
      const l = s.label;
      const center = s.w / 2;
      const y = b.y + b.h * 0.24;
      const w = Math.min(8.8 * l, b.w - 2 * l);
      const p = stage === 1 ? d.ramp(since) : 1;
      const tile = (text, level, color) => {
        const cy = y + level * (1.42 - 0.70 * p) * l;
        const box = {x: center - w / 2, y: cy - 0.61 * l, w, h: 1.22 * l};
        d.card(s, box, {fill: 'pale', line: color});
        d.label(s, box, text, center, cy, {color});
      };
      tile('25 Hz tone  ' + signal.toFixed(2) + ' units²', -1, 'blue');
      tile('Noise  ' + noise.toFixed(2) + ' units²', 1, 'steel');
      g.line(s, center - p * w / 2, y, center + p * w / 2, y, 'deep');
      const base = b.y + b.h * 0.73;
      const left = b.x + 1.6 * l;
      const right = b.x + b.w - 1.6 * l;
      const x = value => left + (db(value) + 15) / 30 * (right - left);
      d.label(s, b, 'Power ratio', center, base - 2.25 * l);
      g.line(s, left, base, right, base, 'ink');
      for (const v of [0.1, 1, 10]) {
        g.line(s, x(v), base - 0.16 * l, x(v), base + 0.16 * l, 'ink');
        d.label(s, b, String(v), x(v), base + 0.65 * l);
      }
      const marker = (value, px, offset, color, show) => {
        const py = base - offset * l;
        g.line(s, px, py, px, base, color, true);
        d.plate(s, String(value), px, py, {color});
        if (show) d.label(s, b, Math.round(db(value)) + ' dB', px, base + 1.85 * l, {color});
      };
      if (stage >= 2) {
        const travel = stage === 2 ? d.ramp(since, 0, 1.2) : 1;
        marker(Number(ratio.toFixed(2)), center + (x(ratio) - center) * travel, 1.1, 'blue', travel === 1);
      }
      if (stage === 3) marker(10, x(10), 1.1 + 0.65 * (1 - d.ramp(since)), 'deep', since >= 1);
      const cursor = left + (right - left) * d.loop(t, 4) / 4;
      g.dot(s, cursor, base, 'orange', 0.1);
    },
  });
})();

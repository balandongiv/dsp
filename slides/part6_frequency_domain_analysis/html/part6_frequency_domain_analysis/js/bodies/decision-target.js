// composition: One motor feeds a speed pointer and an overlay of condition spectra.
(() => {
  const {d, machine, rolling, line, dot, text} = G61;
  Scene.register('decision-target', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const r = Math.min(s.h * 0.16, s.w * 0.1);
      const x = 2 * r + l;
      const y = 2.2 * l + r;
      const sensor = machine(s, x, y, r, t / 2, -1, 1);
      text(s, 'Schematic', s.w / 2, l);
      const left = x + 2.6 * r;
      const w = s.w - left - l;
      const tip = rolling(s, left, y - r / 2, w, r * 0.42, t / 2, 0.5, 0.2, s.blue);
      const cable = [sensor, [sensor[0], y - 1.4 * r], [left - 0.3 * r, y - 1.4 * r]];
      line(s, [...cable, [left - 0.3 * r, tip[1]], tip], s.steel, 0.07, d.DASH);
      const p = stage === 2 ? d.ramp(since, 0, 1) : 0;
      if (p) rolling(s, left + w * (1 - p), y + r / 2, w * p, r * 0.42, t / 2,
        0.5, 0.5, s.purple, d.DASH);
      const top = y + 1.4 * r;
      const bottom = s.h - l;
      const height = bottom - top - 2.2 * l;
      const center = s.w / 2;
      const q = stage === 2 ? d.ramp(since, 1, 1.2) : 0;
      text(s, stage === 1 ? 'Speed question' : 'Condition question', center, top + l);
      const base = stage === 1 ? center : center - (1 - q) * s.w / 4;
      const g = stage === 1 ? d.ramp(since, 0.6, 0.8) : 1;
      line(s, [[l, bottom], [s.w - l, bottom]], s.steel, 0.08);
      for (let i = 0; i < stage; i++) {
        const a = i ? center + (1 - q) * s.w / 4 : base;
        const color = i ? s.purple : s.blue;
        const dash = i ? d.DASH : [];
        const fx = a - (stage === 2 ? s.w * 0.11 : 0);
        const fy = bottom - height * (i ? p : g);
        line(s, [[fx, bottom], [fx, fy]], color, 0.16, dash);
        dot(s, fx, fy, color);
        if (stage === 2) {
          const second = a + s.w * 0.11;
          const upper = bottom - height * (i ? 0.5 * p : 0.2);
          line(s, [[second, bottom], [second, upper]], color, 0.16, dash);
          dot(s, second, upper, color);
        }
      }
      if (stage === 1 && g === 1) {
        const v = bottom - height * (1 - d.ramp(since, 1.4, 0.8));
        line(s, [[base - l, v - l / 2], [base - l / 2, v], [base - l, v + l / 2]], s.orange, 0.2);
      }
    },
  });
})();

// composition: Two loaded motors converge as their operating conditions match.
(() => {
  const {d, machine, rolling, line, dot, text} = G61;
  Scene.register('compare-operating-condition', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const h = (s.h - 3 * l) / 2;
      const r = Math.min(h * 0.29, s.w * 0.085);
      text(s, 'Schematic', s.w / 2, l);
      text(s, 'Operating notes', s.w / 2, s.h - l);
      for (let i = 0; i < 2; i++) {
        const y = 1.5 * l + (i + 0.5) * h;
        const x = 2.1 * r + l;
        const q = stage === 1 ? i : i * (1 - d.ramp(since, 0, 2));
        const load = stage === 1 ? i : i * (1 - d.ramp(since, 2, 1.4));
        const offset = stage === 1 ? i : i * (1 - d.ramp(since, 3.4, 1));
        const u = Math.min(1, since / 2);
        const elapsed = stage === 1 ? 0 : since - 2 * (u - u ** 3 + u ** 4 / 2);
        const turns = (t + 0.25 * i * (t - elapsed)) / 2;
        const sensor = machine(s, x, y, r, turns, -1 + 2 * offset, 1 + load);
        const left = x + 2.6 * r;
        const w = s.w - left - l;
        const color = i ? s.purple : s.blue;
        const dash = i ? d.DASH : [];
        text(s, i ? 'New record' : 'Reference', left + w / 2, y - h * 0.34, color);
        const tip = rolling(s, left, y - h * 0.11, w, h * 0.17, turns, 0.5 + q / 8,
          0.2 + 0.2 * (load + offset), color, dash);
        const cable = [sensor, [sensor[0], y - 1.35 * r], [left - 0.3 * r, y - 1.35 * r]];
        line(s, [...cable, [left - 0.3 * r, tip[1]], tip], s.steel, 0.06, d.DASH);
        const b = y + 0.4 * h;
        line(s, [[left, b], [left + w, b]], s.steel, 0.07);
        const grow = stage === 1 ? d.ramp(since, 0.8, 1) : 1;
        [1, 2].forEach(k => {
          const fx = left + w * k * (1 + q / 4) / 3;
          const fy = b - h * 0.24 * grow * (k === 1 ? 1 : 0.2 + 0.2 * (load + offset));
          line(s, [[fx, b], [fx, fy]], color, 0.17, dash);
          dot(s, fx, fy, color);
        });
      }
    },
  });
})();

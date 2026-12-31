// composition: A suspended span overlooks a twisting deck section in a moving wind field.
'use strict';

partSixOpening('tacoma-cause', ({s, c, d, t, w, stroke, path, circle, plate, arrow, stage, age}) => {
  const cx = w / 2;
  const span = w * 0.29;
  const cy = 372;
  const half = w * 0.21;
  const angle = 0.14 * Math.sin(Math.PI * t);
  const bend = Math.sin(angle);
  const feedback = stage >= 2 ? d.ramp(age, 0, 0.8) : 0;
  plate('Schematic', cx, 30);
  const cable = x => 60 + 83 * (1 - (x / span) ** 2);
  for (const side of [-1, 1]) {
    const x = cx + side * span;
    path([[x, 60], [cx + side * w * 0.465, 173]], s.deep, stroke * 2);
    for (let j = 1; j < 7; j++) {
      const u = j / 7;
      const px = x + side * u * w * 0.175;
      path([[px, 60 + 113 * u], [px, 173]], s.line);
    }
    path([[x - 14, 49], [x + 14, 49], [x + 14, 214], [x - 14, 214]], s.deep, stroke, s.pale);
    for (let y = 69; y < 160; y += 30) {
      path([[x - 11, y], [x + 11, y + 25], [x - 11, y + 25], [x + 11, y]], s.line);
    }
    path([[x - 22, 214], [x + 22, 214]], s.deep, stroke * 5);
    circle(x, 60, 6, s.mid);
  }
  const points = [];
  for (let j = -16; j <= 16; j++) {
    const x = span * j / 16;
    points.push([cx + x, cable(x)]);
    path([[cx + x, cable(x)], [cx + x, 173]], s.line);
  }
  path(points, s.deep, stroke * 2);
  const edge = w * 0.465;
  path([[cx - edge, 173], [cx + edge, 173], [cx + edge, 190], [cx - edge, 190]], s.line, stroke, s.pale);
  path([[cx - edge, 190], [cx + edge, 190]], s.deep, stroke * 3);
  for (const side of [-1, 1]) {
    const x = cx + side * 0.047 * w;
    c.setLineDash([5, 5]);
    path([[x, 193], [cx + side * half, 326]], s.grey);
    c.setLineDash([]);
  }
  plate('Bridge motion', cx, 249);
  plate('Wind forces', cx, 470);
  c.setLineDash([6, 5]);
  path([[cx - half - 25, cy], [cx + half + 25, cy]], s.grey);
  c.setLineDash([]);
  for (const side of [-1, 1]) {
    for (let j = 0; j < 2; j++) {
      const flow = u => {
        const x = (u - 0.5) * w * 0.91;
        const lift = 0.65 * x * bend * Math.exp(-((x / (half * 1.35)) ** 2));
        return [cx + x, cy + side * (54 + j * 22) + lift];
      };
      path(Array.from({length: 61}, (_, k) => flow(k / 60)), s.line);
      const u = d.loop(t / 3 + j * 0.16, 1);
      const [x, y] = flow(u);
      const [, next] = flow(u + 0.01);
      arrow(x, y, Math.atan2(next - y, w * 0.0091), s.mid);
    }
  }
  const deck = (x, y) => [cx + x * Math.cos(angle) - y * bend, cy + x * bend + y * Math.cos(angle)];
  path([deck(-half, -8), deck(half, -8), deck(half, 10), deck(-half, 10)], s.line, stroke, s.pale);
  for (const side of [-1, 1]) {
    const x = side * (half - 9);
    path([deck(x, -8), deck(x, 24)], s.deep, stroke * 5);
    path([deck(x - 12, 24), deck(x + 12, 24)], s.deep, stroke * 3);
    path([deck(x, -8), deck(x, -26)], s.line, stroke * 2);
    path([deck(x - side * 38, -26), deck(x, -26)], s.line, stroke * 2);
    if (stage >= 2) {
      const push = side * Math.cos(Math.PI * t);
      const end = deck(x, push > 0 ? 27 : -29);
      const start = deck(x, (push > 0 ? 27 : -29) + push * 30 * feedback);
      if (Math.abs(push) * feedback > 0.3) {
        path([start, end], s.orange, stroke * 2);
        arrow(...end, Math.atan2(end[1] - start[1], end[0] - start[0]), s.orange);
      }
    }
  }
  circle(cx, cy, 9, s.deep);
  if (stage === 3) {
    const u = d.loop(age, 2) / 2;
    const x = cx + half * 0.74 * Math.cos(2 * Math.PI * u);
    const y = cy + 39 * Math.sin(2 * Math.PI * u);
    circle(x, y, 6, s.orange, s.orange);
  }
});

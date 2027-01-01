(() => {
  'use strict';

  const {record, sampleSlots, ticks, bracket, smooth, blend, robust} = MotionKit.b05s;
  const values = Signals.D;
  const sorted = values.toSorted((a, b) => a - b);
  const order = values.map((v, i) => ({v, i})).sort((a, b) => a.v - b.v);
  const {lower, upper, iqr} = robust(values);
  const gates = [
    {rank: 1.75, v: lower, name: 'Lower quartile'},
    {rank: 5.25, v: upper, name: 'Upper quartile'},
  ];

  record('iqr-definition', scene => {
    const {ctx, art, time, settled, age, line, dash, dot, label, protect} = scene;
    const clock = time + (settled ? 3 : 0);
    const x = rank => 188 + 168 * rank;
    const y = value => 340 - 58 * value;
    const filled = clock >= 2.64;
    const opening = smooth((age(1) - 2.5) / .85);
    const measure = smooth(age(2) / 1.16);
    if (filled && opening > 0) {
      ctx.fillStyle = art.strong;
      const left = x(gates[0].rank);
      const right = x(gates[1].rank);
      ctx.fillRect(left, y(upper), (right - left) * opening, y(lower) - y(upper));
    }
    ticks(scene, [-2, 0, 2], y, 90, 1435);
    for (const [i, value] of sorted.entries()) {
      if (!filled) break;
      const start = x(i) - 61;
      const end = i === sorted.length - 1 ? x(i) + 62 : x(i + 1) - 61;
      line(start, y(value), end, y(value), art.blue || art.line, 7);
      if (i > 0) line(start, y(sorted[i - 1]), start, y(value), art.line, 6);
    }
    const scan = sampleSlots(8, x(0) - 84, x(7) + 84, clock, (i, from, fill) => {
      if (fill <= 0) return;
      const rank = order.findIndex(entry => entry.i === i);
      const t = smooth((clock - .33 * i - .3) / .74);
      dot(blend(from, x(rank), t), blend(469, y(values[i]), t), art.mid, 9);
      label(i + 1, x(i), 508);
    });
    line(scan, 534, scan, 546, art.line);
    for (const gate of gates) {
      const at = x(gate.rank);
      const valueY = y(gate.v);
      if (opening > 0) {
        dash(at, 465, at, blend(465, valueY, opening), art.accent);
        dot(at, blend(465, valueY, opening), art.accent, 11);
      }
      if (opening >= 1) {
        label(gate.name, at, 112);
        label(gate.v.toFixed(2).replace('-', '−'), at, 174);
      }
    }
    if (measure > 0) {
      bracket(scene, 1462, y(lower), blend(y(lower), y(upper), measure));
      if (measure >= 1) label(iqr.toFixed(1), 1577, y(0), {size: 64});
    }
    protect([38, 90, 1650, 549]);
  });
})();

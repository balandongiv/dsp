(() => {
  'use strict';

  const {record, sampleSlots, ticks, bracket, smooth, blend, robust} = MotionKit.b05s;
  const samples = Signals.D;
  const {median, distances, ranked, mad} = robust(samples);
  const order = distances.map((v, i) => ({v, i})).sort((a, b) => a.v - b.v);
  const rank = order.map(entry => entry.i);

  record('mad-definition', scene => {
    const {art, time, settled, age, line, dash, dot, label, stem, card, protect} = scene;
    const clock = time + (settled ? 3 : 0);
    const zero = 222;
    const y = v => zero - v * 52;
    const left = 90;
    const right = 1160;
    const shelf = 482;
    const assembled = clock >= 2.64;
    const travel = assembled ? age(2) : -1;
    card(0, 90, 1202, 269);
    ticks(scene, [-2, 0, 2], y, left, right);
    if (assembled) {
      dash(left, y(median), right, y(median), art.band, 6);
    }
    const scan = sampleSlots(8, left + 23, right - 16, clock, (i, x, fill) => {
      if (fill) stem(x, zero, y(samples[i] * smooth(fill)));
      if (travel < 0) return;
      const t = smooth((travel - i * .085) / 1.34);
      const column = rank.indexOf(i);
      const size = 40 * distances[i];
      const side = Math.sign(samples[i]);
      const angle = Math.PI / 2 * t;
      const cx = blend(x + 15, 99 + column * 131, t);
      const cy = blend(zero - side * size / 2, shelf - 22, t);
      const dx = size * Math.sin(angle) / 2;
      const dy = size * Math.cos(angle) / 2;
      line(cx - dx, cy + side * dy, cx + dx, cy - side * dy, art.accent, 10);
      if (t === 1) label(ranked[column], cx, shelf + 42);
    });
    line(scan, 332, scan, 345, art.mid);
    label('Sample index', 1235, 330, {align: 'left'});
    label('Distance from median', 31, 607, {align: 'left'});
    line(31, shelf, 1132, shelf, art.line);
    if (travel > 1.95) {
      const leftClamp = 438;
      const rightClamp = 677;
      line(leftClamp, shelf + 75, rightClamp, shelf + 75, art.accent);
      line(leftClamp, shelf + 75, leftClamp, shelf + 64, art.accent);
      line(rightClamp, shelf + 75, rightClamp, shelf + 64, art.accent);
      const drop = smooth((travel - 1.95) / .65);
      dot(557, blend(shelf + 75, shelf + 126, drop), art.accent, 9);
      if (drop >= 1) label(mad.toFixed(1), 686, shelf + 125, {size: 56});
    }
    if (travel < 0) {
      bracket(scene, 1171, y(0), y(median) + 2, art.band);
    }
    protect([0, 89, 1203, 363], [24, 430, 1203, 631], [1235, 310, 1520, 351]);
  });
})();

(() => {
  'use strict';

  const kit = MotionKit;
  const {record, sampleSlots, smooth} = kit.b05s;
  const sets = [Signals.A, Signals.B, Signals.C];
  const features = sets.map(kit.features);
  const names = ['A', 'B', 'C'];

  record('magnitudes-on-record', scene => {
    const {ctx, art, time, settled, age, line, dash, dot, label, card, protect} = scene;
    const clock = time + (settled ? 3 : 0);
    const y = v => 482 - v * 63;
    const filled = clock >= 8 * .33;
    label('Absolute acceleration m/s²', 3, 176, {align: 'left'});
    label('Sample index', 1685, 176, {align: 'right'});
    for (const value of [0, 2, 4]) {
      label(value, 35, y(value));
      line(72, y(value), 1669, y(value), art.border, 3);
    }
    for (const [j, values] of sets.entries()) {
      const left = 113 + 527 * j;
      const right = left + 474;
      card(left - 23, 200, 514, 305);
      for (const level of [0, 4]) line(left, y(level), right, y(level), art.border, 3);
      const head = sampleSlots(8, left, right, clock, (i, x, fill, active) => {
        if (!fill) return;
        const magnitude = Math.abs(values[i]) * smooth(fill);
        const tip = y(magnitude);
        const ink = j === 1 && magnitude ? art.accent : art.line;
        ctx.fillStyle = j === 1 && magnitude ? art.accentSoft : art.pale;
        ctx.fillRect(x - 19, tip, 38, y(0) - tip);
        line(x - 19, tip, x + 19, tip, ink);
        if (active) dot(x, tip, ink, 10);
      });
      line(left, y(0), right, y(0));
      line(head, y(0) + 5, head, y(0) + 21, art.mid);
      const stats = features[j];
      if (filled) {
        const roof = y(stats.mav);
        line(left, roof, right, roof, art.blue || art.mid, 7);
      }
      label(names[j], left + 36, 546, {size: 54});
      label(filled ? 'MAV ' + stats.mav.toFixed(2) : '–', left + 262, 546, {size: 56});
    }
    if (filled && age(2) >= 0) {
      dash(72, y(features[0].rms), 1669, y(features[0].rms), art.band, 6);
    }
    protect([0, 153, 1690, 575]);
  });
})();

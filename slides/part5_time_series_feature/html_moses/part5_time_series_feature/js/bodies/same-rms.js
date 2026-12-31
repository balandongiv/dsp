(() => {
  'use strict';

  const kit = MotionKit;
  const {record, sampleSlots, ticks, bracket, smooth} = kit.b05s;
  const records = [Signals.A, Signals.B];
  const levels = records.map(kit.features);

  record('same-rms', scene => {
    const {art, time, settled, age, line, dash, dot, label, stem, card, protect} = scene;
    const clock = time + (settled ? 3 : 0);
    const left = 394;
    const right = 1396;
    for (const [row, values] of records.entries()) {
      const base = 215 + row * 213;
      const y = v => base - 19 * v;
      const {rms, peak} = levels[row];
      card(0, base - 131, 1704, 219);
      ticks(scene, [-4, 0, 4], y, left, 1474);
      label(row ? 'Two impacts B' : 'Smooth A', 46, base - 103, {align: 'left'});
      const read = clock >= 8 * .33;
      if (read) {
        dash(left, y(rms), 1604, y(rms), art.band);
      }

      let pen = base;
      const head = sampleSlots(8, left + 15, right, clock, (i, x, fill, active) => {
        if (active) pen = y(values[i]);
        if (fill > 0) stem(x, base, y(values[i] * smooth(fill)), row === 1 && values[i] !== 0);
      });
      if (read) {
        dash(head, y(4), head, y(-4), art.border, 3);
      }
      if (row === 0) {
        const phase = 2 * Math.PI * clock / (8 * .33);
        const axle = 161;
        const tipX = axle + 54 * Math.cos(phase);
        const tipY = base - 54 * Math.sin(phase);
        kit.circle(scene.ctx, axle, base, 65, {fill: art.pale, stroke: art.line, width: 5});
        line(axle, base, tipX, tipY, art.navy, 8);
        dot(axle, base, art.navy, 12);
        dash(tipX + 10, tipY, 322, tipY, art.line, 5);
        line(322, tipY, 322, pen, art.line, 5);
        dot(322, tipY, art.accent, 11);
      } else {
        line(101, base, 286, base, art.line, 5);
        dot(101 + (clock % .33) / .33 * 185, base, art.line, 12);
      }
      const rise = smooth(age(2) / 1.05);
      if (rise > 0) {
        bracket(scene, 1508, base, y(peak * rise));
      }
      if (rise >= 1) label(peak.toFixed(2), 1658, base - 2, {align: 'right', size: 57});
    }
    label('Acceleration m/s²', 415, 110, {align: 'left'});
    label(clock >= 2.64 ? 'RMS 2.00' : '–', 1658, 110, {align: 'right', size: 56});
    label('Sample index', 1392, 548, {align: 'right'});
    protect([0, 84, 1704, 572]);
  });
})();

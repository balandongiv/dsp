(() => {
  'use strict';

  const {record, smooth, blend} = MotionKit.b05s;
  const recordValues = Signals.Dspike;
  const peak = recordValues.indexOf(Math.max(...recordValues));
  const mod = MotionKit.mod;

  record('rare-event-limit', scene => {
    const {ctx, art, time, age, step, line, dash, dot, label, stem, card, protect} = scene;
    const span = 106;
    const period = span * recordValues.length;
    const offset = mod(time * 88, period);
    const centre = 890 + mod(645 - offset, period);
    const lens = Math.min(1492, Math.max(891, centre));
    const cy = 231;
    const radius = 208;
    const zero = 573;
    const unit = 6;
    card(0, 439, 1704, 161);
    line(4, zero, 1700, zero);
    for (let slot = -1; slot <= 24; slot++) {
      const x = 890 + 645 - offset + (slot - peak - 8) * span;
      if (x < 18 || x > 1686) continue;
      const i = mod(slot, 8);
      const value = recordValues[i];
      stem(x, zero, zero - value * unit, i === peak);
      if (i === peak) dot(x, zero - value * unit, art.accent, 13);
    }

    const mag = 1.33;
    const lensBase = cy + 56;
    const lensY = value => lensBase - value * unit * mag;
    dash(lens, cy + radius, centre, zero - recordValues[peak] * unit, art.line, 4);
    ctx.save();
    ctx.beginPath();
    ctx.arc(lens, cy, radius, 0, 2 * Math.PI);
    ctx.fillStyle = art.card;
    ctx.fill();
    ctx.clip();
    ctx.fillStyle = art.pale;
    ctx.fillRect(lens - radius, lensBase, radius * 2, radius);
    line(lens - radius, lensBase, lens + radius, lensBase);
    for (let i = peak - 1; i <= peak + 1; i++) {
      const x = lens + (i - peak) * span * mag;
      const v = recordValues[i];
      stem(x, lensBase, lensY(v), i === peak);
      label(i + 1, x, lensBase + 55, {size: 43});
    }
    const scan = step === 1 ? (time % 3.9) / 1.3 : (age(2) % 3.9) / 1.3;
    const travel = scan < 2 ? smooth(scan - Math.floor(scan)) + Math.floor(scan) : blend(2, 0, smooth(scan - 2));
    const x = lens + (travel - 1) * span * mag;
    dash(x, cy - 120, x, lensBase - 21, art.line, 5);
    dot(x, cy - 120, art.accent, 10);
    label(recordValues[peak], lens, lensY(recordValues[peak]) - 40, {size: 58});
    ctx.restore();
    ctx.strokeStyle = art.navy;
    ctx.lineWidth = 8;
    ctx.beginPath();
    ctx.arc(lens, cy, radius, 0, 2 * Math.PI);
    ctx.stroke();
    label('Unusual reading', 617, 129, {align: 'right'});
    line(639, 128, lens - radius - 16, 128, art.line);
    label('Nearby samples', 617, 351, {align: 'right'});
    line(639, 350, lens - radius - 16, 350, art.line);
    protect([303, 101, 655, 381], [676, 16, 1703, 437], [0, 439, 1704, 601]);
  });
})();

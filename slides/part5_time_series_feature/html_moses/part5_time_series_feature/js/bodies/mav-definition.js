(() => {
  'use strict';

  const kit = MotionKit;
  const {record, sampleSlots, ticks, blend, smooth} = kit.b05s;
  const values = Signals.B;
  const {mav} = kit.features(values);

  record('mav-definition', scene => {
    const {ctx, art, time, settled, age, line, dash, dot, label, stem, card, protect} = scene;
    const clock = time + (settled ? 3 : 0);
    const zero = 305;
    const unit = 36;
    const left = 99;
    const right = 1032;
    const fold = smooth((age(1) - 1.92) / 1.25);
    const hinge = Math.cos(Math.PI * fold);
    const complete = clock >= 8 * .33 && fold >= 1;
    const drain = complete ? smooth((age(2) - .4) / 1.3) : 0;
    const y = v => zero - v * unit;
    card(38, 121, 1015, 355);
    ctx.fillStyle = art.pale;
    ctx.fillRect(left, zero, right - left, unit * 4 * Math.max(0, hinge));
    if (hinge < 0) {
      ctx.fillStyle = art.strong;
      ctx.fillRect(left, zero + unit * 4 * hinge, right - left, -unit * 4 * hinge);
    }
    ticks(scene, [-4, 0, 4], y, left, right);
    dash(left, zero, right, zero, art.band);
    label('Magnitude', left + 35, 144, {align: 'left'});
    const head = sampleSlots(8, left + 34, right - 8, clock, (i, x, fill) => {
      if (!fill) return;
      const value = values[i];
      const height = value < 0 ? value * hinge : value;
      const shown = blend(height * smooth(fill), mav, drain);
      if (drain > 0) {
        ctx.fillStyle = art.strong;
        ctx.fillRect(x - 41, y(shown), 82, zero - y(shown));
      }
      stem(x, zero, y(shown), value !== 0 && drain < 1);
      label(i + 1, x, 450);
    });
    line(head, zero + 23, head, zero + 36, art.mid);
    line(left + 34, 482, right - 8, 482, art.line);
    label('Eight samples', (left + right) / 2, 526);
    if (drain > 0) {
      const ledge = y(mav);
      line(right + 12, ledge, 1125, ledge, art.blue || art.line);
      dot(blend(right + 14, 1140, drain), ledge, art.accent, 11);
    }
    if (age(2) >= 0) {
      card(1147, 158, 521, 202, art.pale);
      label(drain >= 1 ? mav.toFixed(2) + ' m/s²' : '–', 1407, 254, {size: 72});
    }
    protect([38, 121, 1140, 551], [1147, 158, 1668, 360]);
  });
})();

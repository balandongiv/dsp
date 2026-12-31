(() => {
  'use strict';

  const kit = MotionKit;
  const {axis, dashed, drawStem, ease, measure, recordScene, windowPoints} = kit.b04s;
  const samples = Signals.D;
  const maximum = Math.max(...samples);
  const minimum = Math.min(...samples);
  const peak = kit.features(samples).peak;

  recordScene('peak-span', scene => {
    const {ctx, art, text, stroke, stage, beat, after, protect} = scene;
    const y = value => 290 - 57 * value;
    const points = windowPoints(beat, 197, 992, samples.length, true);
    const ready = beat >= samples.length;
    const travel = scene.state.api.instantStep ? 1 : ready ? ease((beat - samples.length) / 2 + after(2)) : 0;
    const active = ease(after(2) / 1.1);
    const high = y(maximum * travel);
    const low = y(minimum * travel);
    kit.card(ctx, art, 108, 126, 1117, 312);
    axis(scene, 181, 1210, y, [-2, -1, 0, 1, 2]);
    text('Acceleration m/s²', 213, 144, 36, 'left');
    stroke(183, y(0), 1210, y(0), art.navy, 5);
    for (const [i, point] of points.entries()) {
      if (!point.visible) continue;
      const value = samples[i];
      drawStem(scene, point.x, y(0), y(value), ready && Math.abs(value) === peak);
      if (i === samples.indexOf(value) && ready && Math.abs(value) === peak) {
        const end = point.x + 18 + (1350 - point.x - 18) * travel;
        dashed(scene, point.x + 18, y(value), end, y(value), art.accent, 3);
      }
    }
    // Flat beam, fixed jaw and sliding jaw with a vernier scale.
    kit.block(ctx, art, 1432, 118, 69, 346, {width: 5});
    for (let i = 0; i < 22; i++) {
      const tick = 132 + 15 * i;
      stroke(1470 - (i % 5 === 0 ? 23 : 10), tick, 1488, tick, art.navy, i % 5 === 0 ? 3 : 2);
    }
    for (const [index, pos] of [high, low].entries()) {
      const sign = index ? 1 : -1;
      kit.shape(ctx, p => {
        p.moveTo(1350, pos);
        p.lineTo(1432, pos);
        p.lineTo(1432, pos + sign * 44);
        p.lineTo(1378, pos + sign * 44);
        p.closePath();
      }, {fill: art.strong, stroke: art.navy, width: 5});
    }
    kit.block(ctx, art, 1419, low - 33, 94, 66, {width: 5});
    for (let i = -2; i <= 2; i++) {
      stroke(1485, low + 10 * i, 1503, low + 10 * i, art.navy, 2);
    }
    text('Full span', 1615, 445, 37);
    text(ready && travel > 0.99 ? maximum - minimum : '–', 1615, 392, 61);
    if (active > 0.01) {
      const end = y(peak * active);
      const ruler = 1670;
      stroke(ruler, y(0), ruler, end, art.navy, 5);
      for (let i = 0; y(0) - i * 19 >= end; i++) {
        stroke(ruler - 10, y(0) - i * 19, ruler + 10, y(0) - i * 19, art.navy, 4);
      }
      if (ready) measure(scene, ruler, end, y(0), art.accent);
      text('0', 1710, y(0));
      text(ready && active > 0.99 ? peak : '–', 1716, y(peak), 56);
    }
    protect([108, 117, 1760, 465]);
  });
})();

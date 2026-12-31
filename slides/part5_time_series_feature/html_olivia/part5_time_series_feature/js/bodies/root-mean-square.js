(() => {
  'use strict';

  const kit = MotionKit;
  const {dashed, drawStem, ease, recordScene, windowPoints} = kit.b04s;
  const samples = Signals.B;
  const {rms} = kit.features(samples);
  const zero = 293;
  const accelerationUnit = 36;
  const areaUnit = 27;
  const trayWidth = samples.length * rms * areaUnit;

  recordScene('root-mean-square', scene => {
    const {ctx, art, text, stroke, stage, beat, after, protect} = scene;
    const complete = beat >= samples.length;
    const fed = (beat - samples.length) * 0.27;
    const movement = scene.state.api.instantStep ? 10 : complete && stage > 1 ? Math.min(fed, after(2)) : 0;
    const collect = ease(movement / 1.15);
    const level = ease((movement - 1.15) / 0.7);
    const root = ease((movement - 1.85) / 1.05);
    const positions = windowPoints(beat, 166, 447, samples.length);
    for (const [left, width] of [[107, 526], [663, 491], [1184, 625]]) {
      kit.card(ctx, art, left, 96, width, 385, {radius: 12});
    }
    for (const left of [633, 1154]) {
      stroke(left, zero, left + 27, zero, art.navy, 5);
      stroke(left + 17, zero - 9, left + 27, zero, art.navy, 5);
      stroke(left + 17, zero + 9, left + 27, zero, art.navy, 5);
    }
    text('Acceleration m/s²', 160, 123, 36, 'left');
    text('Sample index', 614, 460, 36, 'right');
    text('B', 603, 123, 41);
    text('Squared samples', 909, 123, 42);
    text('Mean', 1307, 123, 42);
    text('√', 1641, 123, 46);
    stroke(157, zero, 612, zero, art.navy, 5);
    for (const value of [-4, 0, 4]) {
      const y = zero - value * accelerationUnit;
      text(String(value).replace('-', '−'), 137, y, 34);
      stroke(152, y, 162, y, art.navy, 4);
    }
    const depot = 1206;
    for (const [i, point] of positions.entries()) {
      if (!point.visible) continue;
      const value = samples[i];
      drawStem(scene, point.x, zero, zero - accelerationUnit * value, value !== 0);
      const side = Math.abs(value) * areaUnit;
      const slot = 690 + 55 * i;
      stroke(slot, 418, slot + 22, 418, art.line, 5);
      if (!side) continue;
      const grow = ease((beat - i) / 1.1);
      const x = (i < 4 ? 735 : 937);
      const start = x + (1 - grow) * (point.x - x);
      const target = i < 4 ? depot : depot + side;
      const left = start + (target - start) * collect;
      const top = 353 - side * grow + (66 + side * grow - side) * collect;
      ctx.save();
      ctx.globalAlpha = 1 - level;
      kit.block(ctx, art, left, top, side * grow, side * grow, {event: true, width: 5});
      if (grow > 0.98 && level < 0.25) text(value ** 2, left + side / 2, top + side / 2, 46);
      ctx.restore();
    }
    stroke(691, 445, 1123, 445, art.line, 4);
    if (level > 0) {
      // The tray is 16 units wide by 2 high, preserving both 16-unit areas.
      const trayTop = 419 - rms * areaUnit;
      ctx.save();
      ctx.globalAlpha = level;
      for (let i = 0; i < samples.length; i++) {
        kit.block(ctx, art, depot + trayWidth * i / samples.length, trayTop, rms * areaUnit,
          rms * areaUnit, {event: i === 0, width: 3});
      }
      ctx.restore();
      const length = rms * areaUnit;
      if (root > 0) {
        const x = depot + (1636 - depot) * root;
        const y = 419 + (349 - 419) * root;
        stroke(x, y, x + length, y, art.accent, 7);
      }
    }
    if (root > 0.9) {
      const returnValue = ease((movement - 2.9) / 0.85);
      text(rms.toFixed(2), 1667, 270, 64);
      const level = zero - rms * accelerationUnit;
      if (returnValue < 1) {
        const x = 1667 + (164 - 1667) * returnValue;
        const y = 292 + (level - 292) * returnValue;
        kit.circle(ctx, x, y, 8, {fill: art.accent});
      } else {
        dashed(scene, 164, level, 613, level, art.mid, 6);
      }
    } else {
      text('–', 1667, 270, 64);
    }
    protect([107, 96, 1809, 481]);
  });
})();

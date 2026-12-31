(() => {
  'use strict';

  const kit = MotionKit;
  const {axis, dashed, drawStem, ease, measure, recordScene, windowPoints} = kit.b04s;
  const samples = Signals.D;
  const offset = Signals.Doffset[0] - samples[0];
  const {mean, sd} = kit.features(samples);

  recordScene('spread-with-offset', scene => {
    const {ctx, art, text, stroke, stage, beat, after, protect} = scene;
    const left = 208;
    const right = 1320;
    const y = value => 413 - value * 53;
    const lift = offset * ease(after(2) / 2.15);
    const ready = beat >= samples.length;
    const points = windowPoints(beat, left + 23, right - left - 55, samples.length, true);
    kit.card(ctx, art, 199, 70, 1140, 472);
    axis(scene, 182, right, y, [-2, 0, 2, 4, 6]);
    text('Acceleration m/s²', 109, 61, 37, 'left');
    text('Sample index', right, 570, 36, 'right');
    const frames = stage > 1 && lift > 0.04 ? [0, lift] : [0];
    for (const [i, height] of frames.entries()) {
      const moving = i > 0;
      const c = mean + height;
      ctx.save();
      ctx.globalAlpha = moving ? Math.min(0.84, lift / 1.5) : 1;
      const top = y(c + 2) - 13;
      kit.rounded(ctx, left, top, right - left, 238, 8, moving ? art.pale : art.card, art.line);
      dashed(scene, left + 5, y(c), right - 7, y(c), art.navy, 5);
      for (const [j, point] of points.entries()) {
        if (!point.visible) continue;
        drawStem(scene, point.x, y(c), y(samples[j] + height));
        if (j === 2 || j === 3) measure(scene, point.x + 33, y(c), y(samples[j] + height), art.accent);
      }
      ctx.restore();
      const label = moving ? 'D + ' + (Math.round(lift * 100) / 100) : 'D';
      if (!moving || lift > 2.55) {
        const mid = y(c);
        stroke(right, mid, right + 28, mid, art.line, 4);
        text(label, 1376, mid - 53, 37, 'left');
        text('SD ' + (ready ? sd.toFixed(2) : '–'), 1376, mid + 2, 57, 'left');
      }
      // The guide shoe rides against the shaft while the frame is lifted.
      kit.block(ctx, art, right - 13, y(c) + 26, 26, 33, {event: moving});
    }
    protect([104, 43, 1343, 591], [1355, 129, 1600, 446]);
  });
})();

(() => {
  'use strict';

  const kit = MotionKit;
  const {dashed, drawStem, ease, measure, recordScene, windowPoints} = kit.b04s;
  const samples = Signals.D;
  const offset = Signals.Doffset[0] - samples[0];
  const {mean, sd} = kit.features(samples);

  recordScene('spread-with-offset', scene => {
    const {ctx, art, text, stroke, stage, beat, after, protect} = scene;
    const y = value => 404 - value * 41;
    const lift = offset * ease(after(2) / 2.15);
    const ready = beat >= samples.length;
    kit.card(ctx, art, 108, 65, 1704, 501);
    text('Acceleration m/s²', 138, 101, 40, 'left');
    text('Sample index', 1780, 536, 40, 'right');
    stroke(249, y(-2), 249, y(6), art.navy, 5);
    for (const value of [-2, 0, 2, 4, 6]) {
      stroke(239, y(value), 249, y(value), art.navy, 5);
      stroke(249, y(value), 1760, y(value), art.border, 2);
      text(String(value).replace('-', '−'), 211, y(value), 40, 'right');
    }
    for (const [i, height] of [0, lift].entries()) {
      if (i && stage < 2) continue;
      const left = i ? 1035 : 292;
      const right = left + 680;
      const mid = y(mean + height);
      text(i ? 'D + ' + Number(height.toFixed(2)) : 'D', i ? left : 605, 101, 40, 'left');
      text('SD ' + (ready ? sd.toFixed(2) : '–'), right, 101, 53, 'right');
      dashed(scene, left, mid, right, mid, art.navy, 5);
      const feed = windowPoints(beat, left + 25, 610, samples.length, true);
      for (const [j, point] of feed.entries()) {
        if (!point.visible) continue;
        const tip = y(samples[j] + height);
        drawStem(scene, point.x, mid, tip);
      }
      measure(scene, right, mid, y(mean + height + Math.max(...samples)), art.accent);
    }
    protect([108, 65, 1812, 566]);
  });
})();

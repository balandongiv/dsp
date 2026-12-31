(() => {
  'use strict';

  const kit = MotionKit;
  const {drawStem, ease, recordScene} = kit.b04s;
  const samples = Signals.D;
  const {mean} = kit.features(samples);
  const departures = samples.map(value => value - mean);
  const area = departures.reduce((sum, value) => sum + value ** 2, 0);
  const unit = 46;

  recordScene('window-variance', scene => {
    const {ctx, art, text, stroke, stage, time, beat, after, protect} = scene;
    const baseline = 231;
    const start = 212;
    const pitch = 142;
    const tileTop = 380;
    const complete = beat >= samples.length;
    const division = stage > 1 && complete ? ease(after(2) / 1.2) : 0;
    kit.card(ctx, art, 109, 65, 1210, 430);
    text('Mean 0', 145, 109, 40, 'left');
    text('Eight samples', 1283, 109, 40, 'right');
    stroke(137, baseline, 1290, baseline, art.navy, 5);
    for (const [i, departure] of departures.entries()) {
      const x = start + pitch * i;
      const growth = ease((beat - i) / .85);
      if (growth <= 0) continue;
      const side = Math.abs(departure) * unit;
      drawStem(scene, x, baseline, baseline - departure * unit * growth);
      kit.block(ctx, art, x - side * growth / 2, tileTop, side * growth, side * growth, {width: 4});
    }
    if (complete) {
      text(area, 1454, 153, 58);
      if (division > 0) {
        const scan = (time % 2.7) / 2.7 * samples.length;
        const side = Math.sqrt(area / samples.length) * unit;
        for (let i = 0; i < samples.length; i++) {
          const x = 1360 + i % 4 * 106;
          const y = 272 + Math.floor(i / 4) * 94;
          kit.block(ctx, art, x, y, side, side, {event: i === Math.floor(scan), width: 3});
        }
        text((area / samples.length).toFixed(1), 1715, 483, 58);
      } else {
        const x = 139 + time % 2.7 / 2.7 * 1148;
        stroke(x, 483, x, 490, art.mid, 5);
      }
    }
    protect([109, 65, 1319, 495], [1358, 119, 1770, 514]);
  });
})();

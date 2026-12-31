(() => {
  'use strict';

  const kit = MotionKit;
  const {dashed, drawStem, ease, recordScene, windowPoints} = kit.b04s;
  const samples = Signals.D;
  const {mean, sd} = kit.features(samples);
  const unit = 260;
  const size = sd * unit;

  recordScene('window-sd', scene => {
    const {ctx, art, text, stroke, beat, after, protect} = scene;
    const ready = beat >= samples.length;
    const edge = ease((beat - 1) / 4);
    const project = scene.state.api.instantStep ? 1 : ready ? ease((beat - samples.length) * 0.27 / 1.2) : 0;
    const transfer = ease(after(2) / 1.3) * project;
    const left = 160;
    const floor = 532;
    const bottom = 447;
    const zero = 1160;
    const x = value => zero + unit * (value - mean);
    kit.block(ctx, art, left, bottom - size * edge, size * edge, size * edge, {width: 6});
    if (edge > 0.8) {
      text('Square area ' + (ready ? (sd ** 2).toFixed(1) : '–'), left + size / 2, bottom - size / 2, 44);
    }
    stroke(left, floor, 1748, floor, art.navy, 7);
    for (const value of [-3, -2, -1, 0, 1, 2]) {
      stroke(x(value), floor, x(value), floor + 13, art.navy, 5);
      text(String(value).replace('-', '−'), x(value), 572);
    }
    text('m/s²', 1799, 572, 36, 'right');
    if (project > 0) {
      const height = bottom + (floor - bottom) * project;
      dashed(scene, left, bottom, left, height, art.line);
      dashed(scene, left + size, bottom, left + size, height, art.line);
      const tape = left + (zero - left) * transfer;
      stroke(tape, height, tape + size, height, art.accent, 8);
      if (project > 0.97) {
        text('Side ' + sd.toFixed(2), left + size / 2, 492, 44);
        for (const sign of [-1, 1]) {
          const at = x(mean + sign * sd);
          dashed(scene, at, 155, at, 366, art.accent, 4);
          kit.circle(ctx, at, floor, 9, {fill: art.accent});
          text((sign < 0 ? '−' : '+') + sd.toFixed(2), at, 572, 38);
        }
      }
    }
    text('D', 1728, 132, 46);
    stroke(zero, 159, zero, 357, art.navy, 5);
    for (const [i, point] of windowPoints(beat, 166, 170, samples.length, true).entries()) {
      if (!point.visible) continue;
      ctx.save();
      ctx.translate(zero, point.x);
      ctx.rotate(Math.PI / 2);
      drawStem(scene, 0, 0, -unit * (samples[i] - mean));
      ctx.restore();
    }
    protect([149, 31, 585, 585], [625, 115, 1774, 369], [626, 527, 1810, 591]);
  });
})();

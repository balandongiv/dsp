(() => {
  'use strict';

  const kit = MotionKit;
  const {axis, dashed, drawStem, ease, measure, recordScene, windowPoints} = kit.b04s;
  const samples = Signals.D;
  const offset = Signals.Doffset[0] - samples[0];
  const maximum = Math.max(...samples);
  const minimum = Math.min(...samples);

  recordScene('extremes-with-offset', scene => {
    const {ctx, art, text, stroke, stage, beat, elapsed, protect} = scene;
    const height = offset * ease((beat - samples.length - 1) / 6.4);
    const y = value => 373 - value * 51;
    const secondBeat = beat - samples.length + (scene.state.api.instantStep ? samples.length : 0);
    const ready = secondBeat >= samples.length;
    kit.card(ctx, art, 108, 48, 1695, 430);
    axis(scene, 185, 185, y, [-2, 0, 2, 4, 6]);
    stroke(183, y(0), 1790, y(0), art.navy, 11);
    text('Acceleration m/s²', 111, 20, 37, 'left');
    text('Sample index', 1787, 20, 36, 'right');
    text('D', 250, 239, 46);
    text('D + 4', 1012, 20, 39);
    dashed(scene, 925, 92, 925, 475, art.line, 3);
    for (const [i, at] of [beat, secondBeat].entries()) {
      const shift = i ? (scene.state.api.instantStep ? offset : height) : 0;
      const side = i ? 953 : 220;
      const points = windowPoints(at, side, 527, samples.length, true);
      const complete = i ? ready : beat >= samples.length;
      const top = y(maximum + shift);
      const bottom = y(minimum + shift);
      if (i && height > 0.04) {
        ctx.fillStyle = art.pale;
        ctx.fillRect(side - 7, top, 563, bottom - top);
      }
      if (i && height > 0.04) dashed(scene, side - 7, y(shift), side + 556, y(shift), art.line);
      for (const [j, point] of points.entries()) {
        if (point.visible) drawStem(scene, point.x, y(shift), y(samples[j] + shift), samples[j] === maximum);
      }
      const bracket = side + 631;
      if (stage > 1 && (complete || (i && secondBeat > 0))) {
        measure(scene, bracket, top, bottom, art.navy, 6);
        text(complete ? maximum - minimum : '–', bracket + 29, (top + bottom) / 2 - 29, 56, 'left');
      }
      if (complete || (i && secondBeat > 0)) {
        const anchor = i ? 1720 : 760;
        if (i) dashed(scene, bracket + 21, top, anchor - 15, top, art.accent);
        measure(scene, anchor, top, y(0), art.accent, 6);
        const maxMagnitude = Math.max(Math.abs(maximum + shift), Math.abs(minimum + shift));
        text(complete ? Number(maxMagnitude.toFixed(1)) : '–', anchor + 32, (top + y(0)) / 2, 56);
      }
    }
    protect([108, 3, 1830, 82], [108, 249, 925, 480], [940, 83, 1810, 480]);
  });
})();

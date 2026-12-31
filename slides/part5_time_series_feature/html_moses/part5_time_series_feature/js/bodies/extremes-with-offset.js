(() => {
  'use strict';

  const kit = MotionKit;
  const {dashed, drawStem, ease, measure, recordScene, windowPoints} = kit.b04s;
  const samples = Signals.D;
  const offset = Signals.Doffset[0] - samples[0];
  const maximum = Math.max(...samples);
  const minimum = Math.min(...samples);

  recordScene('extremes-with-offset', scene => {
    const {ctx, art, text, stroke, stage, beat, elapsed, protect} = scene;
    const height = offset * ease((beat - samples.length - 1) / 6.4);
    const y = value => 385 - value * 39;
    const secondBeat = beat - samples.length + (scene.state.api.instantStep ? samples.length : 0);
    const ready = secondBeat >= samples.length;
    kit.card(ctx, art, 108, 76, 1695, 412);
    stroke(196, y(-2), 196, y(6), art.navy, 5);
    for (const value of [-2, 0, 2, 4, 6]) {
      stroke(187, y(value), 196, y(value), art.navy, 4);
      text(String(value).replace('-', '−'), 160, y(value), 40);
    }
    stroke(183, y(0), 1790, y(0), art.navy, 11);
    text('Acceleration m/s²', 135, 111, 40, 'left');
    text('Sample index', 1770, 111, 40, 'right');
    text('D', 640, 111, 46);
    text('D + 4', 1220, 111, 40);
    dashed(scene, 925, 152, 925, 475, art.line, 3);
    for (const [i, at] of [beat, secondBeat].entries()) {
      const shift = i ? (scene.state.api.instantStep ? offset : height) : 0;
      const side = i ? 973 : 237;
      const points = windowPoints(at, side, 463, samples.length, true);
      const complete = i ? ready : beat >= samples.length;
      const top = y(maximum + shift);
      const bottom = y(minimum + shift);
      if (i && height > 0.04) {
        ctx.fillStyle = art.pale;
        ctx.fillRect(side - 7, top, 499, bottom - top);
      }
      if (i && height > 0.04) dashed(scene, side - 7, y(shift), side + 492, y(shift), art.line);
      for (const [j, point] of points.entries()) {
        if (point.visible) drawStem(scene, point.x, y(shift), y(samples[j] + shift), samples[j] === maximum);
      }
      const bracket = side + 500;
      if (stage > 1 && (complete || (i && secondBeat > 0))) {
        measure(scene, bracket, top, bottom, art.navy, 6);
        text(complete ? maximum - minimum : '–', bracket + 43, (top + bottom) / 2 - 36, 52, 'left');
      }
      if (complete || (i && secondBeat > 0)) {
        const anchor = i ? 1700 : 836;
        if (i) dashed(scene, bracket + 21, top, anchor - 15, top, art.accent);
        measure(scene, anchor, top, y(0), art.accent, 6);
        const maxMagnitude = Math.max(Math.abs(maximum + shift), Math.abs(minimum + shift));
        text(complete ? Number(maxMagnitude.toFixed(1)) : '–', anchor + 44, (top + y(0)) / 2, 52);
      }
    }
    protect([108, 76, 1803, 488]);
  });
})();

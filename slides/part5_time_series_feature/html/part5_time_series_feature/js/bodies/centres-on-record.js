(() => {
  'use strict';

  const kit = MotionKit;
  const {axis, dashed, drawStem, ease, recordScene, windowPoints} = kit.b04s;
  const original = Signals.D;
  const changed = Signals.Dspike;
  const spikeIndex = original.findIndex((value, i) => value !== changed[i]);

  recordScene('centres-on-record', scene => {
    const {ctx, art, text, stroke, stage, beat, after, protect} = scene;
    const sweep = scene.state.api.instantStep ? beat : kit.mod(beat, 23);
    const complete = sweep >= original.length;
    const replacement = ease(after(2) / 1.25);
    const comparison = original.map((value, i) => value + (changed[i] - value) * replacement);
    const y = value => 391 - 16.5 * value;
    kit.card(ctx, art, 207, 49, 760, 389);
    kit.card(ctx, art, 995, 49, 783, 389);
    axis(scene, 190, 1778, y, [-2, 0, 5, 10, 15, 20]);
    stroke(217, 391, 967, 391, art.border, 3);
    stroke(995, 391, 1778, 391, art.border, 3);
    text('Acceleration m/s²', 194, 25, 37, 'left');
    text('Sample index', 1778, 464, 36, 'right');
    for (const [i, values] of [original, comparison].entries()) {
      const left = i ? 1010 : 218;
      const right = i ? 1766 : 955;
      const centre = kit.features(values).mean;
      const ranked = [...values].sort((a, b) => a - b);
      const median = (ranked[3] + ranked[4]) / 2;
      text(i ? 'D′' : 'D', left + 20, 94, 46, 'left');
      kit.rounded(ctx, left + 105, 56, 280, 118, 6, art.card);
      stroke(left + 120, 92, left + 168, 92, art.mid, 6);
      text('Mean ' + (complete ? Number(centre.toFixed(2)) : '–'), left + 186, 92, 39, 'left');
      dashed(scene, left + 120, 150, left + 168, 150, art.navy, 5);
      text('Median ' + (complete ? median : '–'), left + 186, 150, 39, 'left');
      for (const [index, point] of windowPoints(sweep, left + 28, right - left - 68, values.length).entries()) {
        if (point.visible) drawStem(scene, point.x, y(0), y(values[index]), i > 0 && index === spikeIndex);
      }
      if (complete) {
        stroke(left, y(centre), right, y(centre), art.mid, 6);
        dashed(scene, left, y(median), right, y(median), art.navy, 5);
      }
    }
    protect([110, 5, 570, 49], [205, 49, 1785, 169], [110, 355, 1785, 481], [990, 169, 1785, 354]);
  });
})();

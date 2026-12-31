(() => {
  'use strict';

  const kit = MotionKit;
  const {drawStem, ease, recordScene, windowPoints} = kit.b04s;
  const samples = Signals.D;
  const {mean, sd} = kit.features(samples);
  const departures = samples.map(value => value - mean);
  const area = departures.reduce((sum, value) => sum + value ** 2, 0);
  const unit = 55;
  const tileColumns = new Map();
  let large = 0;
  let small = 0;
  for (const [i, departure] of departures.entries()) {
    // Four 2×2 squares, followed by the four 1×1 squares in a 2×2 bay.
    tileColumns.set(i, Math.abs(departure) === 2
      ? [2 * large++, 0]
      : [8 + small % 2, Math.floor(small++ / 2)]);
  }

  recordScene('window-variance', scene => {
    const {ctx, art, text, stroke, stage, time, beat, after, protect} = scene;
    const complete = beat >= samples.length;
    const replay = stage === 3 && !scene.state.api.instantStep;
    const second = after(2);
    const cycle = kit.mod(Math.max(0, second - 5), 10);
    const phase = replay && second > 5 ? 5 - Math.min(cycle, 10 - cycle) : Math.min(second, 5);
    const packing = stage > 1 && complete ? ease((phase - 0.1) / 1.8) : 0;
    const division = stage > 1 && complete ? ease((phase - 2) / 0.85) : 0;
    const release = stage > 1 ? ease((phase - 3.3) / 0.85) : 0;
    const baseline = 259;
    const left = 625;
    const top = 456;
    kit.card(ctx, art, 107, 85, 1040, 328);
    text('Mean 0', 133, 119, 38, 'left');
    text('Eight samples', 1116, 119, 38, 'right');
    stroke(131, baseline, 1122, baseline, art.navy, 5);
    const points = windowPoints(beat, 145, 970, samples.length);
    for (const [i, {x, visible}] of points.entries()) {
      if (!visible) continue;
      const departure = departures[i];
      const side = Math.abs(departure) * unit;
      const growth = ease((beat - i) / 0.9);
      const tileSide = side * (growth + (1 - growth) * packing);
      const [column, row] = tileColumns.get(i);
      const fromY = departure > 0 ? baseline - tileSide : baseline;
      const x0 = x - tileSide / 2;
      const x1 = left + column * unit;
      const y1 = top + row * unit;
      if (division < 1) {
        ctx.save();
        ctx.globalAlpha = 1 - division;
        kit.block(ctx, art, x0 + (x1 - x0) * packing, fromY + (y1 - fromY) * packing,
          tileSide, tileSide, {width: 4});
        ctx.restore();
      }
      drawStem(scene, x, baseline, baseline - departure * unit);
    }
    if (packing > 0.99) {
      const piece = area / samples.length / 2 * unit;
      for (let i = 0; i < samples.length; i++) {
        if (!division || (i && release >= 1)) continue;
        ctx.save();
        ctx.globalAlpha = i ? division * (1 - release) : division;
        kit.block(ctx, art, left + piece * i, top, piece, 2 * unit, {event: i === 0, width: 4});
        ctx.restore();
      }
      if (division < 0.5) text(area, left + 5 * unit, 428, 58);
      else if (release > 0.8) text((sd ** 2).toFixed(1), left + piece / 2, 428, 58);
    } else {
      const scan = 132 + kit.mod(time / 3, 1) * 984;
      stroke(scan, 381, scan, 396, art.mid, 5);
    }
    protect([107, 85, 1147, 412], [618, 403, 1180, 573]);
  });
})();

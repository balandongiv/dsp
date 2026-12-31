(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('outlier-definition', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const value = stage < 2 ? 2 : 2 + 18 * kit.clamp(elapsed / 0.8, 0, 1);
    const samples = Signals.D.slice();
    samples[6] = value;
    kit.card(ctx, art, 108, 116, 1704, 489);
    const level = v => 528 - v * 18;
    ctx.fillStyle = art.strong;
    ctx.fillRect(195, level(2), 1580, 72);
    text('Acceleration m/s²', 355, 147);
    text('Expected range', 1010, 458);
    text('Sample index', 1650, 586);
    for (const v of [20, 2, -2]) {
      text(String(v).replace('-', '−'), 155, level(v));
      stroke(195, level(v), 1775, level(v), art.line, 3);
    }
    const offset = 150 * Math.cos(time * 1.3);
    samples.forEach((sample, i) => {
      const x = 355 + 175 * i + offset;
      const color = i === 6 && stage > 1 ? art.accent : art.mid;
      const y = level(sample);
      stroke(x, 528, x, y, color, 7);
      kit.circle(ctx, x, y, 11, {fill: color});
      if (i === 6 && stage > 2) kit.circle(ctx, x, y, 24, {stroke: art.accentInk, width: 5});
    });
    protect([108, 116, 1812, 157], [108, 444, 1812, 605]);
  });
})();

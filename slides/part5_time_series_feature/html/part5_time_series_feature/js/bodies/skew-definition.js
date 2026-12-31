(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('skew-definition', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const samples = Signals.C;
    const {mean, sd, skewness} = kit.features(samples);
    kit.card(ctx, art, 108, 183, 1150, 420);
    text('Standardised departure', 365, 209);
    text('Signed cube', 254, 385);
    for (const y of [305, 555]) stroke(140, y, 1230, y, art.navy);
    kit.stemPositions(time * 1.55, 8, 150, 1070, (i, x, age) => {
      const value = (samples[i] - mean) / sd;
      const cube = value ** 3;
      const height = cube * 27.5 * kit.clamp(age, 0, 1);
      const color = cube > 1 ? art.accent : art.mid;
      stroke(x, 305, x, 305 - value * 32, color, 6);
      kit.circle(ctx, x, 305 - value * 32, 11, {fill: color});
      ctx.fillStyle = color;
      ctx.fillRect(x - 26, 555, 52, -height);
      if (stage === 2 && elapsed < 1 && cube && i === 2) {
        const t = kit.clamp(elapsed, 0, 1);
        const dest = 1460;
        text(String(cube).replace('-', '−'), x + (dest - x) * t, 555 - height + (42 - 555 + height) * t);
      }
    });
    const value = stage > 1 ? skewness * kit.clamp(elapsed, 0, 1) : 0;
    const angle = value * 0.55;
    kit.shape(ctx, p => {
      p.moveTo(1560, 168);
      p.lineTo(1500, 268);
      p.lineTo(1620, 268);
      p.closePath();
    }, {fill: art.strong, stroke: art.line});
    stroke(1440, 168 - 120 * Math.tan(angle), 1680, 168 + 120 * Math.tan(angle), art.navy, 10);
    kit.circle(ctx, 1560, 168, 16, {fill: art.card, stroke: art.navy});
    text('−1', 1440, 218);
    text('+1', 1680, 250);
    text(stage > 1 && elapsed >= 1 ? '+' + skewness.toFixed(2) : '–', 1560, 55, 60);
    protect([108, 183, 1258, 603], [1430, 65, 1800, 281]);
  });
})();

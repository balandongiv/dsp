(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('shape-limits', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const original = Signals.Dspike;
    const replay = original.slice().reverse();
    const phase = kit.mod(time * 1.55, 8);
    for (const [row, samples] of [original, replay].entries()) {
      const y = 232 + row * 346;
      kit.card(ctx, art, 108, y - 149, 1190, 171);
      stroke(130, y, 1270, y, art.navy, 4);
      samples.forEach((value, i) => {
        const x = 200 + i * 145;
        const color = value === 20 ? art.accent : art.mid;
        stroke(x, y, x, y - value * 6.4, color, 7);
        kit.circle(ctx, x, y - value * 6.4, 11, {fill: color});
      });
      const x = 200 + phase * 145;
      stroke(x, y - 140, x, y + 15, art.line, 4);
      const i = Math.floor(phase);
      const t = phase - i;
      const at = 200 + i * 145;
      const from = y - samples[i] * 6.4;
      kit.circle(ctx, at + (1350 - at) * t, from + (305 - from) * t, 12, {fill: art.mid});
    }
    text('Original trace', 305, 125);
    kit.card(ctx, art, 1350, 105, 462, 407, {active: true});
    text('Shape summary', 1580, 161);
    text('K = ' + kit.features(original).kurtosis.toFixed(2), 1580, 256, 62);
    stroke(1390, 315, 1770, 315, art.line);
    text('Settings', 1580, 374);
    text('8 samples', 1580, 451, 50);
    protect([108, 83, 1298, 248], [108, 429, 1298, 600], [1350, 105, 1812, 512]);
  });
})();

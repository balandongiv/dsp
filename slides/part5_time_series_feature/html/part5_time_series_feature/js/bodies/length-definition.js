(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('length-definition', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const fraction = stage === 1 ? 1 : 1 - 0.9 * kit.clamp(elapsed / 1.5, 0, 1);
    const center = 960;
    const radius = 810 * fraction;
    const samples = Signals.glitch;
    const clock = kit.mod(time / 5, 1);
    const trace = (x, y, w, h, start, count) => {
      kit.card(ctx, art, x, y, w, h);
      kit.recordTrace(sheet, state, {x, y, w, h}, start, count);
      const event = x + w * (5000 - start) / count;
      stroke(event, y, event, y + h * 25 / 33, art.accent, 6);
      const cursor = x + w * clock;
      stroke(cursor, y, cursor, y + h, art.navy, 4);
    };
    trace(150, 246, 1620, 59, 0, samples.length);
    kit.window(sheet, 150, 1770, 238);
    kit.window(sheet, center - radius, center + radius, 329);
    if (radius < 145) {
      stroke(center - radius, 329, 800, 429, art.line);
      stroke(center + radius, 329, 1770, 429, art.line);
    }
    trace(800, 429, 970, 166, 4500, 1000);
    text('Same centre sample', 1210, 391);
    text('Duration s', 240, 329);
    if (stage > 1) {
      for (const [x, y, count, duration] of [[239, 399, '10,000', '1'], [535, 399, '1,000', '0.1']]) {
        text(count, x, y - 34, 34);
        stroke(x - 80, y, x + 80, y, art.navy);
        text('10,000', x, y + 34, 34);
        text('= ' + duration, x + 151, y, 40);
      }
    }
    protect([108, 237, 1812, 308], [800, 366, 1770, 597]);
  });
})();

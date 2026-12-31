(() => {
  'use strict';

  const kit = MotionKit;
  const {drawStem, ease, recordScene} = kit.b04s;
  const samples = Signals.B;
  const {rms} = kit.features(samples);
  const zero = 300;
  const unit = 26;
  const shareSide = rms * unit;

  recordScene('root-mean-square', scene => {
    const {ctx, art, text, stroke, stage, time, beat, after, protect} = scene;
    const movement = stage > 1 ? after(2) : 0;
    const acquire = stage > 1 ? Math.max(beat, samples.length + 1) : beat;
    const root = ease((movement - 2.45) / 1.1);
    for (const [left, width] of [[90, 524], [654, 480], [1174, 638]]) {
      kit.card(ctx, art, left, 96, width, 411, {radius: 12});
    }
    for (const left of [619, 1139]) {
      stroke(left, 280, left + 30, 280, art.navy, 5);
      stroke(left + 20, 271, left + 30, 280, art.navy, 5);
      stroke(left + 20, 289, left + 30, 280, art.navy, 5);
    }
    text('Acceleration m/s²', 137, 125, 40, 'left');
    text('Sample index', 584, 472, 40, 'right');
    text('B', 578, 134, 40);
    text('Squared samples', 894, 134, 42);
    text('Mean', 1380, 134, 42);
    text('√', 1664, 134, 46);
    stroke(205, zero, 580, zero, art.navy, 5);
    for (const value of [-4, 0, 4]) {
      const y = zero - value * 29;
      text(String(value).replace('-', '−'), 144, y, 40);
      stroke(192, y, 205, y, art.navy, 4);
    }
    for (const [i, value] of samples.entries()) {
      const grow = ease((acquire - i) / .9);
      if (grow <= 0) continue;
      const x = 224 + i * 48;
      const tip = zero - 29 * value * grow;
      drawStem(scene, x, zero, tip, value !== 0);
      const side = Math.abs(value) * unit;
      if (side === 0) {
        const rank = samples.slice(0, i).filter(sample => sample === 0).length;
        const slot = 711 + 67 * rank;
        stroke(slot, 414, slot + 30, 414, art.line, 5);
        continue;
      }
      const square = i < 4 ? 735 : 953;
      const top = 340 - side * grow;
      kit.block(ctx, art, square, top, side * grow, side * grow, {event: true, width: 5});
      if (grow > .98) text(value ** 2, square + side / 2, top + side / 2, 42);
    }
    if (stage >= 2) {
      const selected = Math.floor(time * 2.2) % 8;
      for (let i = 0; i < 8; i++) {
        const at = movement - i * .16;
        const fill = ease((at - .75) / .45);
        const column = 1210 + i % 4 * 84;
        const row = 226 + Math.floor(i / 4) * 94;
        kit.block(ctx, art, column, row, shareSide, shareSide, {event: i === 0, width: 4});
        if (at > 0 && at < 1) {
          const from = i < 4 ? 787 : 1005;
          const t = ease(at);
          const color = art.accent;
          kit.circle(ctx, from + (column + shareSide / 2 - from) * t,
            366 + (row + shareSide / 2 - 366) * t, 7, {fill: color});
        }
        if (fill > 0) {
          ctx.save();
          ctx.globalAlpha = fill * (selected === i ? 1 : .65);
          kit.block(ctx, art, column + 4, row + 4, shareSide - 8, shareSide - 8, {event: true, width: 2});
          ctx.restore();
        }
      }
      if (root > 0) {
        const x = 1210 + 429 * ease((root - .25) / .6);
        const y = 413 - 85 * ease((root - .84) / .16);
        stroke(x, y, x + shareSide * Math.min(1, root * 4), y, art.accent, 7);
      }
    }
    text(root >= .98 ? rms.toFixed(2) : '–', 1664, 250, 64);
    protect([90, 96, 1812, 507]);
  });
})();

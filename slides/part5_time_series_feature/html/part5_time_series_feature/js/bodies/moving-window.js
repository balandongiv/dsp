(() => {
  'use strict';
  const {box, circle, ease} = WindowExamples;

  MotionKit.wideScene('moving-window', scene => {
    const {ctx, art, text, stroke, stage, time, protect} = scene;
    const shift = ease(.5 - .5 * Math.cos(time * 2.3));
    const x = i => 189 + i * 171;
    const floor = [165, 430];
    const frameWidth = 684;
    protect([104, 30, 1140, 553]);
    for (const y of floor) {
      box(ctx, art, 106, y - 79, 1034, 155, art.strong, art.navy);
      box(ctx, art, 116, y - 41, 1014, 78, art.card, null, 4);
      for (let i = 0; i < 15; i++) {
        const p = 128 + i * 67;
        box(ctx, art, p, y - 67, 34, 16, art.card, art.line, 3);
        box(ctx, art, p, y + 49, 34, 16, art.card, art.line, 3);
      }
    }
    ctx.save();
    ctx.globalAlpha = .28 + .72 * shift;
    for (const i of [2, 3]) {
      box(ctx, art, x(i) - 26, floor[0] - 49, 52, 388, art.accentSoft, art.accent, 10);
      stroke(x(i), floor[0] + 36, x(i), floor[1] - 34, art.accent, 5);
    }
    ctx.restore();
    for (const [row, y] of floor.entries()) {
      for (let i = 0; i < 6; i++) {
        circle(ctx, x(i), y, 24, i === 2 || i === 3 ? art.accent : art.navy);
        MotionKit.label(scene.sheet, String(i + 1), x(i), y, {
          align: 'center', size: 34, color: art.card,
        });
      }
      ctx.save();
      if (row === 0) ctx.setLineDash([16, 12]);
      ctx.lineWidth = 6;
      box(ctx, art, x(0) - 54 + (row ? 342 * shift : 0), y - 83, frameWidth, 164, null, art.navy);
      ctx.restore();
    }
    text('Old frame', 106, 42, 38, 'left');
    text('Shared pair', 845, 42, 38);
    text('New frame', 106, 551, 38, 'left');
    if (stage >= 2) {
      for (const [left, right, symbol, y] of [
        [x(0) - 49, x(3) + 49, 'N', 275],
        [x(0) - 49, x(2) - 49, 'h', 313],
      ]) {
        stroke(left, y, right, y, art.line, 4);
        stroke(left, y - 8, left, y + 8, art.line, 4);
        stroke(right, y - 8, right, y + 8, art.line, 4);
        text(symbol, symbol === 'N' ? right + 32 : left - 12, y, 34, symbol === 'N' ? 'left' : 'right');
      }
      if (shift > .78) {
        const center = (x(2) + x(3)) / 2;
        box(ctx, art, center - 34, 291, 68, 52, art.card, null, 8);
        text('2', center, 319, 42);
      }
    }
  });
})();

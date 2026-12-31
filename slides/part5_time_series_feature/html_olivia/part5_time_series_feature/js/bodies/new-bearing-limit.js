(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('new-bearing-limit', ({ctx, art, text, stroke, stage, time, elapsed, protect}) => {
    const onRail = 140 + kit.mod(time * 114, 1220);
    const railY = 340;
    kit.rounded(ctx, 102, railY, 1360, 28, 7, art.strong, art.navy);
    for (let x = 155; x < 1200; x += 166) {
      kit.circle(ctx, x, 354, 8, {fill: art.card, stroke: art.line, width: 3});
    }
    kit.markedBearing(ctx, art, onRail, 275, 65, (onRail - 140) / 65, 1);
    kit.markedBearing(ctx, art, 140 + kit.mod(onRail - 140 + 498, 1220), 285, 55,
      (onRail + 498) / 55, stage >= 3 ? 3 : 2, stage >= 3);
    const direction = stage === 2 ? 1 : -1;
    const turn = stage > 1 ? kit.clamp(elapsed * 1.4, 0, 1) : 1;
    const gate = direction * (2 * turn - 1) * .57;
    ctx.save();
    ctx.translate(1370, railY + 7);
    ctx.rotate(gate);
    kit.rounded(ctx, -104, -10, 205, 19, 7, art.pale, art.navy);
    kit.circle(ctx, 0, 0, 15, {fill: art.band, stroke: art.navy, width: 4});
    ctx.restore();
    for (const [x, name] of [[123, 'Training'], [1339, 'Test']]) {
      kit.rounded(ctx, x, 453, 458, 141, 14, art.strong, art.navy);
      kit.rounded(ctx, x + 69, 536, 320, 45, 7, art.card, art.line);
      text(name, x + 229, 559, 40);
    }
    const path = (x, y, color) => {
      kit.shape(ctx, p => {
        p.moveTo(1368, 370);
        p.bezierCurveTo(1370, 400, x, 370, x, y);
      }, {stroke: color, width: 5});
    };
    if (stage === 1) {
      const t = kit.mod(time * .8, 1);
      for (const [dest, delay] of [[350, 0], [1572, .16]]) {
        path(dest, 487, art.accent);
        const p = kit.mod(t + delay, 1);
        const x = 1368 + (dest - 1368) * (p * p * (3 - 2 * p));
        const y = 371 + p * 119;
        kit.rounded(ctx, x - 52, y - 17, 104, 34, 5, art.accentSoft, art.accent);
        kit.motorTrace(ctx, art, {left: x - 42, right: x + 42, y, amplitude: 9, time});
      }
      kit.rounded(ctx, 746, 419, 301, 55, 11, art.accentSoft, art.accent);
      text('Same bearing', 897, 447, 40);
    } else {
      const dest = stage >= 3 ? 1572 : 350;
      const p = kit.mod(elapsed / 2.8, 1);
      const x = 1368 + (dest - 1368) * (p * p * (3 - 2 * p));
      const y = 372 + 118 * p;
      path(dest, 493, art.line);
      kit.markedBearing(ctx, art, x, y, 39, p * 8, stage >= 3 ? 3 : 2, stage >= 3);
      kit.rounded(ctx, x + 44, y - 18, 108, 36, 5, art.card, art.navy);
      kit.motorTrace(ctx, art, {left: x + 51, right: x + 143, y, amplitude: 10, time});
      kit.markedBearing(ctx, art, dest - 74, 492, 34, 0, stage >= 3 ? 3 : 2);
    }
    text('Schematic', 679, 574, 38, 'left');
    protect([75, 205, 1810, 600]);
  });
})();


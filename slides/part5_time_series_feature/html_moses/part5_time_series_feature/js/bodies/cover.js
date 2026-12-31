(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('cover', ({ctx, art, text, stroke, time, protect}) => {
    ctx.save();
    ctx.translate(0, -198);
    const right = 1465;
    const level = 415;
    const angle = 2.1 * time;
    const roll = kit.mod(time, 6);
    const bracket = 1200 - Math.min(3, roll) * 112;
    const drop = kit.clamp((roll - 3) * 1.7, 0, 1);
    const tagY = 478 + 65 * drop;
    kit.shape(ctx, p => {
      p.moveTo(1380, 365);
      p.lineTo(1465, 365);
      p.bezierCurveTo(1510, 160, 1800, 160, 1845, 397);
      p.quadraticCurveTo(1850, 461, 1814, 511);
      p.lineTo(1475, 511);
      p.lineTo(1453, 471);
      p.lineTo(1380, 471);
      p.closePath();
    }, {fill: art.strong, stroke: art.navy, width: 5});
    kit.markedBearing(ctx, art, 1655, 376, 148, angle, 1);
    for (const x of [1527, 1784]) {
      kit.circle(ctx, x, 489, 8, {fill: art.line, stroke: art.navy, width: 3});
    }
    kit.rounded(ctx, 105, 363, 1368, 108, 12, art.card, art.line);
    stroke(127, level, right, level, art.border);
    kit.motorTrace(ctx, art, {left: 130, right, y: level, amplitude: 31, time, dots: true});
    kit.shape(ctx, p => {
      p.moveTo(bracket - 205, 483);
      p.lineTo(bracket - 205, 502);
      p.lineTo(bracket, 502);
      p.lineTo(bracket, 483);
    }, {stroke: art.navy, width: 5});
    const tag = bracket - 103;
    if (drop < .5) stroke(tag, 504, tag, tagY + 40, art.accentInk);
    kit.rounded(ctx, tag - 102, tagY + 18, 204, 43, 9, art.accentSoft, art.accent);
    ctx.restore();
    text('Decision', tag, tagY - 159);
    text('Signal', 850, 126, 40);
    protect([102, 162, 1476, 276], [769, 105, 931, 147], [1380, 10, 1850, 331], [756, 282, 1115, 409]);
  }, undefined, 410);
})();


(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('turbine-warning', ({ctx, art, text, stroke, time, protect}) => {
    ctx.translate(0, 108);
    const baseline = 548;
    const top = baseline - 420;
    for (const amount of [0, 160, 840]) {
      const y = baseline - amount / 2;
      stroke(769, y, 1141, y, art.border, 3);
    }
    stroke(769, top, 769, baseline, art.navy, 5);
    stroke(769, baseline, 1141, baseline, art.navy, 5);
    text('0', 742, baseline, 36);
    text('µm', 781, top - 35, 36, 'left');
    for (const [x, value, word, color] of [
      [869, 160, 'maximum', art.band], [1036, 840, 'at failure', art.accent],
    ]) {
      const y = baseline - value / 2;
      kit.rounded(ctx, x - 47, y, 94, value / 2, 4, color);
      text(value + ' µm', x, y - 88, 56);
      text(word, x, y - 29);
    }
    kit.shape(ctx, p => {
      p.moveTo(1160, 80);
      p.lineTo(1160, 25);
      p.lineTo(1450, -96);
      p.lineTo(1920, 20);
      p.lineTo(1920, 598);
      p.lineTo(1160, 598);
      p.closePath();
    }, {fill: art.pale, stroke: art.line, width: 5});
    for (const x of [1210, 1300, 1390, 1760, 1850]) {
      kit.rounded(ctx, x, 27, 58, 66, 6, art.card, art.line);
      stroke(x + 29, 28, x + 29, 93, art.line, 3);
    }
    kit.shape(ctx, p => {
      p.moveTo(1160, 373);
      p.bezierCurveTo(1270, 365, 1330, 354, 1500, 418);
      p.bezierCurveTo(1700, 493, 1770, 512, 1920, 490);
      p.lineTo(1920, 575);
      p.bezierCurveTo(1770, 585, 1650, 568, 1530, 515);
      p.bezierCurveTo(1360, 438, 1260, 450, 1160, 467);
      p.closePath();
    }, {fill: art.strong, stroke: art.line, width: 5});
    for (let i = 0; i < 11; i++) {
      const x = 1180 + kit.mod(i * 71 + time * 84, 720);
      const y = 400 + (x - 1180) * .19 + 9 * (i % 3);
      stroke(x, y, x + 18, y + 4, art.mid, 6);
    }
    kit.rounded(ctx, 1407, 124, 355, 173, 16, art.card, art.navy);
    for (let x = 1429; x < 1750; x += 30) stroke(x, 144, x, 278, art.line, 3);
    kit.rounded(ctx, 1555, 227, 53, 193, 8, art.navy, art.navy);
    const key = 1581 + 19 * Math.sin(time * 2.1);
    stroke(key, 251, key, 398, art.strong, 7);
    kit.rotor(ctx, art, 1581, 209, 67, time * 2.1);
    kit.rotor(ctx, art, 1581, 432, 106, time * 2.1);
    text('Schematic', 1756, 330, 38);
    protect([734, 117, 1160, 663], [1158, 115, 1320, 710], [1320, 12, 1920, 710]);
  }, undefined, 716);
})();


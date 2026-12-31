(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('cell-lead', ({ctx, art, text, stroke, stage, time, protect}) => {
    kit.shape(ctx, p => {
      p.moveTo(109, 299);
      p.bezierCurveTo(124, 262, 213, 282, 324, 276);
      p.bezierCurveTo(472, 260, 518, 223, 663, 216);
      p.lineTo(1110, 216);
      p.bezierCurveTo(1274, 217, 1382, 244, 1504, 269);
      p.quadraticCurveTo(1759, 271, 1817, 290);
      p.lineTo(1817, 401);
      p.lineTo(109, 401);
      p.closePath();
    }, {fill: art.strong, stroke: art.navy, width: 6});
    kit.shape(ctx, p => {
      p.moveTo(490, 272);
      p.quadraticCurveTo(585, 236, 680, 235);
      p.lineTo(1110, 235);
      p.quadraticCurveTo(1268, 235, 1409, 272);
      p.closePath();
    }, {fill: art.card, stroke: art.line, width: 5});
    for (const x of [765, 1060]) {
      stroke(x, 237, x, 272, art.line, 6);
      stroke(x, 272, x, 298, art.line, 4);
      stroke(x + 18, 286, x + 68, 286, art.navy, 6);
    }
    kit.rounded(ctx, 134, 271, 98, 28, 6, art.card, art.line);
    kit.rounded(ctx, 1693, 264, 83, 26, 6, art.card, art.line);
    for (const x of [362, 1538]) {
      kit.circle(ctx, x, 374, 96, {fill: art.navy});
      kit.circle(ctx, x, 374, 62, {fill: art.card, stroke: art.line, width: 5});
      kit.circle(ctx, x, 374, 30, {fill: art.strong, stroke: art.navy, width: 4});
      for (let i = 0; i < 6; i++) {
        const angle = i * Math.PI / 3;
        kit.circle(ctx, x + 45 * Math.cos(angle), 374 + 45 * Math.sin(angle), 6, {fill: art.line});
      }
    }
    kit.rounded(ctx, 498, 300, 924, 102, 11, art.card, art.navy);
    for (let i = 0; i < 15; i++) {
      const x = 519 + i * 59;
      kit.block(ctx, art, x, 322, 48, 59, {event: i === 7});
      stroke(x + 17, 314, x + 31, 314, i === 7 ? art.accentInk : art.line, 5);
    }
    text('Cell 25', 957, 437, 42);
    text('Schematic', 1741, 466, 36);
    const first = 355;
    const second = 1490;
    kit.rounded(ctx, 105, 513, 1710, 39, 10, art.strong, art.line);
    stroke(118, 532, 1802, 532, art.navy, 5);
    for (const mark of [first, second]) {
      stroke(mark, 505, mark, 555, art.navy, 6);
      kit.circle(ctx, mark, 532, 10, {fill: art.card, stroke: art.navy, width: 5});
    }
    const cursor = 126 + 1664 * kit.mod(time / 6, 1);
    stroke(126, 532, cursor, 532, art.accent, 5);
    kit.shape(ctx, p => {
      p.moveTo(cursor - 17, 507);
      p.lineTo(cursor + 17, 507);
      p.lineTo(cursor, 539);
      p.closePath();
    }, {fill: art.accentSoft, stroke: art.accentInk, width: 5});
    text('marked', first, 576, 36);
    text('Clear voltage drop', second, 576, 38);
    if (stage >= 2) {
      stroke(first, 490, 822, 490, art.accent, 4);
      stroke(1062, 490, second, 490, art.accent, 4);
      for (const [x, sign] of [[first, 1], [second, -1]]) {
        stroke(x, 490, x + 18 * sign, 480, art.accent, 4);
        stroke(x, 490, x + 18 * sign, 500, art.accent, 4);
      }
      text('240 s', 942, 489, 56);
    }
    protect([107, 262, 478, 476], [478, 213, 1314, 476], [1314, 256, 1820, 482], [102, 479, 1819, 602]);
  });
})();


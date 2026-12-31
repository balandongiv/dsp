(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('why-one-spike', ({ctx, art, text, stroke, stage, time, protect}) => {
    const beat = Math.sin(time * 6);
    kit.rounded(ctx, 91, 494, 510, 71, 14, art.strong, art.navy);
    kit.rounded(ctx, 91, 462, 510, 51, 14, art.card, art.line);
    kit.rounded(ctx, 120, 437, 103, 40, 16, art.pale, art.line);
    for (const x of [125, 556]) stroke(x, 563, x, 594, art.navy, 16);
    kit.profilePerson(ctx, art, 553, 430, 416, {turn: -Math.PI / 2, reach: -23});
    kit.profilePerson(ctx, art, 1654, 595, 382, {face: -1, reach: -22});
    const electrodes = [[310, 421], [1627, 372]];
    kit.shape(ctx, p => {
      p.moveTo(...electrodes[0]);
      p.bezierCurveTo(402, 403, 520, 397, 601, 442);
      p.moveTo(1435, 442);
      p.bezierCurveTo(1510, 442, 1506, 372, ...electrodes[1]);
    }, {stroke: art.navy, width: 5});
    for (const [i, [x, y]] of electrodes.entries()) {
      kit.circle(ctx, x, y, 17, {fill: art.card, stroke: art.navy, width: 4});
      kit.circle(ctx, x, y, 7 + beat * 2, {fill: art.mid});
      const caption = i ? 1655 : 291;
      text(i ? 'Standing' : 'Lying', caption, 50);
      text('RMSSD ' + (i ? '269%' : '413%'), caption, 110, 48);
      if (stage >= 2) text('SDNN ' + (i ? '47%' : '54%'), caption, 172, 48);
    }
    kit.shape(ctx, p => {
      p.moveTo(601, 442);
      for (let x = 602; x < 1435; x += 3) {
        const t = kit.mod(x - time * 175, 210);
        const wave = 46 * Math.exp(-(((t - 92) / 9) ** 2)) - 26 * Math.exp(-(((t - 108) / 6) ** 2));
        p.lineTo(x, 442 - wave);
      }
      p.lineTo(1435, 442);
    }, {stroke: art.mid, width: 6});
    if (stage >= 2) {
      stroke(980, 442, 980, 387, art.accent, 9);
      kit.circle(ctx, 980, 387, 10, {fill: art.accent});
    }
    text('Researcher-added artifact', 1015, 510);
    text('Schematic', 1015, 571);
    protect([105, 28, 499, 195], [92, 395, 602, 598], [1430, 25, 1812, 598], [605, 375, 1428, 597]);
  });
})();


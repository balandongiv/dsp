(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('why-kurtosis', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    kit.shape(ctx, p => {
      p.moveTo(0, 605);
      p.quadraticCurveTo(960, 284, 1920, 605);
      p.closePath();
    }, {fill: art.strong, stroke: art.navy});
    for (const x of [440, 710, 960, 1510]) {
      const y = 444 + 161 * ((x - 960) / 960) ** 2;
      stroke(x - 70, y + 53, x + 45, y + 53, art.line, 3);
      stroke(x - 40, y + 72, x + 90, y + 72, art.line, 3);
    }
    const source = 1330;
    stroke(source, 465, source, 520, art.accentInk, 9);
    kit.circle(ctx, source, 465, 16, {fill: art.accent, stroke: art.accentInk});
    for (const x of [1090, source, 1550]) {
      for (let j = 0; j < 3; j++) {
        const t = kit.mod(time * 0.45 + j / 3, 1);
        const u = x + (1330 - x) * t;
        const y = 464 - 188 * t;
        kit.shape(ctx, p => {
          p.moveTo(u - 52, y);
          p.quadraticCurveTo(u, y - 39, u + 52, y);
        }, {stroke: x === source ? art.accent : art.mid, width: 5});
      }
    }
    for (const x of [1120, 1550]) {
      kit.block(ctx, art, x, 44, 225, 104);
      for (let j = 0; j < 5; j++) {
        for (let k = 0; k < 2; k++) kit.block(ctx, art, x + 5 + j * 43, 49 + k * 48, 41, 45, {width: 2});
      }
    }
    kit.block(ctx, art, 1350, 24, 190, 136);
    stroke(1445, 160, 1330, 228, art.navy, 15);
    kit.circle(ctx, 1330, 228, 112, {fill: art.card, stroke: art.navy});
    ctx.save();
    ctx.translate(1330, 228);
    ctx.rotate(time);
    for (let i = 0; i < 12; i++) {
      stroke(0, 0, 110, 0, art.line, 3);
      ctx.rotate(Math.PI / 6);
    }
    for (const r of [33, 66, 91]) kit.circle(ctx, 0, 0, r, {stroke: art.line, width: 2});
    ctx.restore();
    stroke(1330, 228, 1330, 292, art.navy, 8);
    kit.circle(ctx, 1330, 292, 14, {fill: art.mid, stroke: art.navy});
    text('Schematic', 1680, 185);
    if (stage > 1) {
      kit.card(ctx, art, 1450, 225, 362, 130);
      text('Gaussian 3', 1631, 253);
      stroke(1480, 288, 1782, 288, art.line);
      stroke(1631, 272, 1631, 304, art.navy, 6);
      text('Below 3', 1540, 327);
      text('Above 3', 1725, 327);
    }
    protect([1080, 20, 1812, 430], [108, 446, 1812, 605]);
  });
})();

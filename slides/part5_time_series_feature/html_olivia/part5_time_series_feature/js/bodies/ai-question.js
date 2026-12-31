(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('ai-question', ({ctx, art, text, stroke, stage, time, protect}) => {
    const fork = p => {
      p.moveTo(105, 218);
      p.lineTo(352, 218);
      p.bezierCurveTo(430, 218, 425, 106, 542, 106);
      p.lineTo(1525, 106);
      p.bezierCurveTo(1622, 106, 1626, 220, 1778, 220);
      p.moveTo(352, 218);
      p.bezierCurveTo(447, 218, 422, 325, 553, 325);
      p.lineTo(1525, 325);
      p.bezierCurveTo(1616, 325, 1604, 220, 1778, 220);
    };
    kit.shape(ctx, fork, {stroke: art.line, width: 53});
    kit.shape(ctx, fork, {stroke: art.strong, width: 43});
    kit.motorTrace(ctx, art, {left: 109, right: 346, y: 218, amplitude: 31, time});
    text('Schematic', 120, 266, 38, 'left');
    text('Forecasting', 540, 63, 42, 'left');
    kit.rounded(ctx, 805, 45, 476, 128, 15, art.card, art.navy);
    stroke(825, 106, 1254, 106, art.border, 3);
    kit.motorTrace(ctx, art, {left: 828, right: 1044, y: 106, amplitude: 28, time});
    ctx.save();
    ctx.setLineDash([17, 12]);
    kit.motorTrace(ctx, art, {left: 1044, right: 1253, y: 106, amplitude: 28, time: time + 1.9});
    ctx.restore();
    stroke(1044, 60, 1044, 148, art.line, 4);
    if (stage >= 2) {
      text('Risk ranking', 490, 261, 42, 'left');
      for (const [i, h] of [40, 73, 34].entries()) {
        kit.block(ctx, art, 692 + i * 140, 453 - h, 136, h);
      }
      const shift = kit.clamp((Math.sin(time * 1.4) + .46) / .92, 0, 1);
      for (let i = 0; i < 3; i++) {
        const x = 699 + 140 * (i === 0 ? shift : i === 1 ? 1 - shift : 2);
        const base = [413 - 33 * shift, 380 + 33 * shift, 419][i];
        kit.machine(ctx, art, x, base - 92, 122, 98, time * 2.1);
        for (const fin of [0, 1, 2]) stroke(x + 77 + fin * 11, base - 58, x + 77 + fin * 11, base - 24, art.line, 3);
      }
      const coordinate = score => 1162 + (score - .5) * 1150;
      kit.rounded(ctx, 1130, 425, 680, 175, 13, art.card, art.border);
      text('AUROC', 1176, 460, 38, 'left');
      stroke(1162, 513, 1737, 513, art.navy, 5);
      for (const [score, name] of [[.731, 'MOMENT'], [.957, 'small network']]) {
        const x = coordinate(score);
        stroke(x, 497, x, 532, score > .9 ? art.accent : art.line, 7);
        text(score.toFixed(3), x, 470, 56);
        text(name, x, 570, 34);
      }
      text('0.5', 1162, 550, 36);
      text('1', 1771, 533, 36);
    }
    const cursor = 110 + kit.mod(time * 130, 240);
    kit.circle(ctx, cursor, 218, 8, {fill: art.mid});
    protect([104, 185, 360, 285], [536, 40, 1289, 175], [480, 237, 751, 284],
      [687, 287, 1118, 455], [1130, 424, 1811, 603]);
  });
})();


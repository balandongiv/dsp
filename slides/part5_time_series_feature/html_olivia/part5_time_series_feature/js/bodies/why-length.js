(() => {
  'use strict';
  const kit = MotionKit;

  function heartCutaway(ctx, art, time) {
    const beat = kit.mod(time, 1);
    const contraction = offset => Math.max(0, 1 - Math.abs(beat - offset) * 7) * .12;
    kit.shape(ctx, p => {
      p.moveTo(228, 163);
      p.bezierCurveTo(240, 47, 405, 39, 419, 147);
      p.lineTo(378, 166);
      p.bezierCurveTo(361, 89, 287, 110, 289, 188);
      p.closePath();
    }, {fill: art.strong, stroke: art.navy, width: 6});
    kit.rounded(ctx, 133, 104, 59, 155, 15, art.pale, art.navy);
    kit.shape(ctx, p => {
      p.moveTo(150, 175);
      p.bezierCurveTo(98, 201, 99, 332, 144, 390);
      p.bezierCurveTo(181, 440, 246, 508, 327, 526);
      p.bezierCurveTo(402, 478, 449, 376, 439, 260);
      p.bezierCurveTo(436, 174, 381, 154, 324, 170);
      p.quadraticCurveTo(282, 148, 240, 168);
      p.quadraticCurveTo(190, 146, 150, 175);
      p.closePath();
    }, {fill: art.strong, stroke: art.navy, width: 6});
    for (const [x, fill] of [[185, art.card], [353, art.pale]]) {
      ctx.save();
      ctx.translate(x, 235);
      ctx.scale(1 - contraction(.19), 1);
      kit.shape(ctx, p => {
        p.moveTo(-46, 16);
        p.bezierCurveTo(-65, -42, -22, -68, 19, -53);
        p.bezierCurveTo(50, -42, 62, -8, 47, 26);
        p.quadraticCurveTo(2, 55, -46, 16);
        p.closePath();
      }, {fill, stroke: art.line, width: 5});
      ctx.restore();
      ctx.save();
      ctx.translate(x, 305);
      ctx.scale(1 - contraction(.47), 1 - contraction(.47));
      kit.shape(ctx, p => {
        p.moveTo(-46, -13);
        if (x < 250) {
          p.bezierCurveTo(-70, 60, 2, 131, 83, 177);
          p.bezierCurveTo(51, 118, 51, 33, 48, -5);
        } else {
          p.bezierCurveTo(-61, 54, -35, 119, -17, 166);
          p.bezierCurveTo(48, 117, 70, 40, 48, -5);
        }
        p.quadraticCurveTo(1, -40, -46, -13);
        p.closePath();
      }, {fill, stroke: art.navy, width: 5});
      kit.shape(ctx, p => {
        p.moveTo(-36, -17);
        p.lineTo(-3, 1);
        p.lineTo(32, -15);
      }, {stroke: art.line, width: 5});
      ctx.restore();
    }
    kit.shape(ctx, p => {
      p.moveTo(267, 268);
      p.quadraticCurveTo(272, 401, 321, 481);
    }, {stroke: art.navy, width: 8});
  }

  kit.wideScene('why-length', ({ctx, art, text, stroke, time, protect}) => {
    heartCutaway(ctx, art, time);
    text('Schematic', 280, 564, 38);
    const at = kit.mod(time / 5, 1);
    const tracks = ['10 s', '120 s', '4–5 min reference'];
    for (let i = 0; i < 3; i++) {
      const y = 143 + 137 * i;
      const length = [480, 815, 1300][i];
      kit.card(ctx, art, 500, y - 55, length, 108);
      text(tracks[i], 520, y - 27, 36, 'left');
      const start = i === 2 ? 880 : 680;
      const end = 500 + length;
      kit.shape(ctx, p => {
        p.moveTo(start, y + 12);
        for (let x = start; x < end; x += 3) {
          const phase = kit.mod(x - time * 100, 125);
          const pulse = 39 * Math.exp(-(((phase - 45) / 6) ** 2)) - 16 * Math.exp(-(((phase - 56) / 5) ** 2));
          p.lineTo(x, y + 12 - pulse);
        }
      }, {stroke: art.mid, width: 5});
      const cursor = start + (end - start) * at;
      stroke(cursor, y - 18, cursor, y + 38, art.navy, 5);
      if (i < 2) text(i ? 'r = 0.956' : 'r ≈ 0.76', end + 36, y, 48, 'left');
    }
    protect([99, 58, 454, 587], [500, 88, 1810, 475]);
  });
})();


(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('why-skew', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const x = 410 + 1280 * Math.abs(1 - kit.mod(time / 5, 2));
    for (const side of [0, 1]) {
      const base = 201 + 257 * side;
      const bottom = 300 + 306 * side;
      const y = u => base + (side ? 1 : -1) * (12 * Math.sin(u / 20) + 105 * (Math.cos(u / 62) ** 16 - 0.1964));
      if (!state.steel) state.steel = [];
      if (!state.steel[side]) {
        const plate = document.createElement('canvas');
        plate.width = 1920;
        plate.height = 608;
        const ctx = plate.getContext('2d');
        const stroke = (x1, y1, x2, y2, color, width) => {
          ctx.strokeStyle = color;
          ctx.lineWidth = width;
          kit.line(ctx, x1, y1, x2, y2);
        };
        state.steel[side] = plate;
        ctx.save();
        ctx.beginPath();
        ctx.moveTo(0, bottom);
        for (let u = 0; u <= 1920; u += 2) ctx.lineTo(u, y(u));
        ctx.lineTo(1920, bottom);
        ctx.closePath();
        ctx.fillStyle = art.strong;
        ctx.fill();
        ctx.strokeStyle = art.navy;
        ctx.lineWidth = 4;
        ctx.stroke();
        ctx.clip();
        for (let u = -300; u < 1920; u += 23) stroke(u, bottom, u + 300, bottom - 300, art.line, 2);
        ctx.restore();
      }
      ctx.drawImage(state.steel[side], 0, 0);
      kit.card(ctx, art, 108, bottom - 83, 300, 66);
      text(side ? 'Different shape' : 'Equal roughness', 258, bottom - 50);
      const tip = y(x);
      stroke(x - 115, base - 73, x, tip - 24, art.navy, 12);
      kit.circle(ctx, x - 115, base - 73, 17, {fill: art.card, stroke: art.navy});
      kit.shape(ctx, p => {
        p.moveTo(x - 12, tip - 28);
        p.lineTo(x, tip);
        p.lineTo(x + 12, tip - 28);
        p.closePath();
      }, {fill: art.accent, stroke: art.accentInk});
    }
    text('Schematic', 1650, 70);
    protect([108, 123, 1812, 210], [108, 399, 1812, 505]);
  });
})();

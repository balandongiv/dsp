(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('window-size-picture', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const amount = (1 + Math.cos(time * 1.4)) / 2;
    const size = 125 + amount * 151;
    const cx = 1350;
    const cy = 306;
    kit.paperStrip(ctx, art, 680, 8, 1130, 590);
    for (let j = 0; j < 9; j++) {
      stroke(728, 102 + j * 49, 1650 - (j % 3) * 87, 102 + j * 49, art.grid, 4);
    }
    kit.block(ctx, art, cx - 90, cy - 90, 180, 180, {event: true});
    kit.circle(ctx, cx, cy, 72, {fill: art.accentSoft, stroke: art.accent, width: 6});
    kit.shape(ctx, p => {
      p.moveTo(cx - 48, cy);
      p.lineTo(cx - 12, cy + 29);
      p.lineTo(cx + 42, cy - 37);
    }, {stroke: art.accentInk, width: 11});
    ctx.fillStyle = 'rgba(23,59,101,0.25)';
    ctx.fillRect(680, 8, 1130, cy - size - 8);
    ctx.fillRect(680, cy + size, 1130, 598 - cy - size);
    ctx.fillRect(680, cy - size, cx - size - 680, size * 2);
    ctx.fillRect(cx + size, cy - size, 1810 - cx - size, size * 2);
    ctx.strokeStyle = art.navy;
    ctx.lineWidth = 10;
    ctx.strokeRect(cx - size, cy - size, size * 2, size * 2);
    text('Wide view', 870, 84);
    text('Narrow view', 870, 510);
    kit.block(ctx, art, 730, 265, 280, 50, {active: false});
    ctx.fillStyle = art.accent;
    ctx.fillRect(732, 267, 276 * (90 / size) ** 2, 46);
    protect([680, 8, 1810, 598]);
  });
})();

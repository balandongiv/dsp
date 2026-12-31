(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('seesaw-tail', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const reach = 410 - 290 * Math.cos(time * 1.1);
    const angle = kit.clamp((reach - 450) / 2400 + 0.024 * Math.sin(time * 3.3), -0.095, 0.095);
    kit.shape(ctx, p => {
      p.moveTo(800, 285);
      p.lineTo(630, 600);
      p.lineTo(970, 600);
      p.closePath();
    }, {fill: art.strong, stroke: art.navy});
    ctx.save();
    ctx.translate(800, 285);
    ctx.rotate(angle);
    kit.block(ctx, art, -550, -12, 1500, 36);
    for (let x = -530; x < 950; x += 80) stroke(x, 5, x + 55, 5, art.line, 2);
    for (const x of [-270, -150, -30]) kit.luggage(ctx, art, x, -12, false);
    kit.luggage(ctx, art, reach, -12, true);
    for (const sign of [-1, 1]) {
      const stride = sign * 18 * Math.sin(time * 8);
      stroke(reach + sign * 25, -22, reach + sign * 25 + stride, -12, art.navy, 6);
    }
    ctx.restore();
    kit.circle(ctx, 800, 285, 24, {fill: art.card, stroke: art.navy});
    text('Near-left bags', 280, 119);
    text('Far-right bag', 1460, 75);
    protect([145, 94, 424, 139], [250, 119, 1750, 400], [630, 415, 875, 600]);
  });
})();

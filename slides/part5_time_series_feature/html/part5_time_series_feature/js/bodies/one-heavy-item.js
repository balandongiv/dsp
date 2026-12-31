(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('one-heavy-item', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const cycle = kit.mod(time * 1.3, 11);
    const heavy = stage === 1;
    const unload = kit.clamp((cycle - 9) / 2, 0, 1);
    const load = (kit.clamp(cycle, 0, 8) + (heavy ? 3 * kit.clamp(cycle - 6, 0, 1) : 0)) * (1 - unload);
    const y = 428 + load * 7;
    for (let x = 0; x < 1920; x += 370) {
      stroke(x, 0, x, 600, art.border, 3);
      stroke(x, 220, x + 370, 220, art.border, 3);
    }
    kit.block(ctx, art, 0, 428, 750, 48);
    for (let x = 30; x < 750; x += 64) {
      kit.circle(ctx, x, 452, 20, {fill: art.card, stroke: art.navy});
      stroke(x - 15 * Math.cos(time), 452 - 15 * Math.sin(time), x + 15 * Math.cos(time), 452 + 15 * Math.sin(time));
    }
    kit.block(ctx, art, 750, y, 1170, 35);
    for (const x of [950, 1660]) {
      kit.shape(ctx, p => {
        p.moveTo(x, y + 35);
        for (let j = 1; j <= 10; j++) p.lineTo(x + 30 * (-1) ** j, y + 35 + (585 - y) * j / 10);
      }, {stroke: art.navy, width: 5});
    }
    kit.block(ctx, art, 780, 583, 1080, 22);
    kit.circle(ctx, 1590, 163, 150, {fill: art.card, stroke: art.navy});
    for (let j = 0; j <= 12; j++) {
      const a = (j - 6) * 0.23;
      stroke(1590 + 105 * Math.sin(a), 163 - 105 * Math.cos(a), 1590 + 128 * Math.sin(a), 163 - 128 * Math.cos(a));
    }
    const angle = (load - 6) * 0.23;
    stroke(1590, 163, 1590 + 100 * Math.sin(angle), 163 - 100 * Math.cos(angle), art.accent, 9);
    kit.circle(ctx, 1590, 163, 15, {fill: art.navy});
    text('Unchanged bags', 325, 226);
    text('One heavy bag', 1110, 224);
    for (let i = 0; i < 8; i++) {
      const x = Math.min(1780 - 132 * i, 750 + (cycle - i) * 175) + unload * 1200;
      if (x < -50 || x > 1970) continue;
      const bottom = 428 + (y - 428) * kit.clamp((x - 710) / 80, 0, 1);
      ctx.save();
      ctx.translate(x, bottom);
      ctx.scale(1.13, 1.13);
      kit.luggage(ctx, art, 0, 0, i === 6 && heavy);
      ctx.restore();
    }
    if (cycle > 9) {
      const next = (cycle - 9) * 350 - 40;
      for (let x = next; x > -50; x -= 175) {
        ctx.save();
        ctx.translate(x, 428);
        ctx.scale(1.13, 1.13);
        kit.luggage(ctx, art, 0, 0, false);
        ctx.restore();
      }
    }
    protect([108, 245, 1812, 605], [1430, 10, 1750, 315]);
  });
})();

(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('histogram-definition', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const samples = Signals.B;
    const cycle = stage === 1 ? 1 : 8;
    const phase = kit.mod(time * 1.7, cycle + 0.8);
    const count = Math.min(cycle, Math.floor(phase));
    const level = v => 338 - v * 47;
    const at = i => 244 + i * 90;
    text('Acceleration m/s²', 315, 77);
    text('Sample count', 1095, 72);
    stroke(190, 108, 190, 558, art.navy);
    stroke(190, 332, 925, 332, art.navy);
    for (const bin of [-4, 0, 4]) {
      const y = level(bin);
      const n = samples.slice(0, count).filter(v => v === bin).length;
      text(String(bin).replace('-', '−'), 145, y);
      stroke(195, y, 1255, y, art.border, 2);
      kit.block(ctx, art, 945, y - 41, 300, 82, {active: false});
      ctx.fillStyle = art.mid;
      ctx.fillRect(947, y - 39, n * 49, 78);
      text(n, 980 + n * 49, y, 56);
    }
    for (let i = 0; i < samples.length; i++) {
      const x = at(i);
      const y = level(samples[i]);
      stroke(x, 332, x, y, art.mid, 6);
      kit.circle(ctx, x, y, 12, {fill: i === count ? art.accent : art.mid});
      text(i + 1, x, 580);
    }
    if (count < cycle) {
      const x = at(count);
      const y = level(samples[count]);
      const n = samples.slice(0, count).filter(v => v === samples[count]).length;
      kit.circle(ctx, x + (945 + n * 49 - x) * (phase - count), y, 15, {fill: art.accent});
    }
    protect([108, 60, 1300, 600]);
  });
})();

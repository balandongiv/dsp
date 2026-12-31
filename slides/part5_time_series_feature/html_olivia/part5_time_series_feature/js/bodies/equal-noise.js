(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('equal-noise', ({ctx, art, text, stroke, stage, time, protect}) => {
    kit.rounded(ctx, 0, 4, 1920, 592, 5, art.pale, art.border);
    kit.rounded(ctx, 942, 106, 36, 433, 4, art.strong, art.line);
    kit.rounded(ctx, 0, 535, 1920, 64, 8, art.strong, art.line);
    for (let x = 325; x < 1920; x += 145) stroke(x, 566, x + 68, 566, art.line, 3);
    const pulse = kit.mod(time, 4.4);
    const strike = stage >= 2 ? Math.max(0, 1 - Math.abs(pulse - 1.12) / .35) : 0;
    for (const left of [0, 970]) {
      kit.machine(ctx, art, left + 119, 321, 308, 191, time * 2.1);
      kit.block(ctx, art, left + 197, 283, 45, 67);
      const pressY = 398 + (left ? 40 * strike : 0);
      kit.block(ctx, art, left + 370, 347, 41, 92);
      kit.block(ctx, art, left + 346, pressY, 107, 19, {event: Boolean(left && strike)});
      kit.block(ctx, art, left + 340, 456, 117, 23);
      const meter = left + 726;
      kit.rounded(ctx, meter - 59, 330, 118, 117, 17, art.card, art.navy);
      kit.rounded(ctx, meter - 75, 385, 150, 45, 9, art.pale, art.navy);
      kit.rounded(ctx, meter - 64, 399, 92, 16, 3, art.band);
      stroke(meter, 447, meter, 521, art.navy, 10);
      stroke(meter - 38, 528, meter + 38, 528, art.navy, 7);
      for (const offset of [0, 32, 64]) {
        const radius = 60 + offset + kit.mod(time * 38, 33);
        kit.shape(ctx, p => p.arc(left + 399, 423, radius, -.62, .31), {stroke: art.line, width: 5});
      }
      if (left && stage >= 2 && pulse > 1.1 && pulse < 2.65) {
        for (const offset of [0, 42, 84]) {
          const radius = 52 + offset + (pulse - 1.1) * 65;
          kit.shape(ctx, p => p.arc(left + 403, 424, radius, -.82, .41),
            {stroke: art.accent, width: 9});
        }
      }
      const walk = kit.mod(time * 48 + left * .2, 311);
      kit.profilePerson(ctx, art, left + 460 + walk, 535, 201, {
        phase: time * 5.4, hearing: true,
      });
      text(left ? 'Noise with impacts' : 'Steady noise', left + 643, 291, 41);
    }
    text('Schematic', 165, 566);
    protect([105, 270, 901, 587], [1068, 270, 1810, 538]);
  });
})();


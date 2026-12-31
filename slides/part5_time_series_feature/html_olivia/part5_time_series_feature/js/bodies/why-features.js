(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('why-features', ({ctx, art, text, stroke, stage, time, elapsed, sheet, protect}) => {
    const angle = time * 2.1;
    kit.shape(ctx, p => {
      p.moveTo(100, 364);
      p.lineTo(100, 281);
      p.bezierCurveTo(240, 290, 205, 327, 355, 327);
      p.quadraticCurveTo(460, 327, 470, 270);
      p.lineTo(610, 270);
      p.lineTo(610, 318);
      p.quadraticCurveTo(488, 318, 465, 364);
      p.closePath();
    }, {fill: art.strong, stroke: art.line, width: 5});
    kit.rotor(ctx, art, 350, 271, 92, angle);
    kit.rounded(ctx, 328, 153, 44, 39, 8, art.pale, art.navy);
    kit.machine(ctx, art, 728, 183, 406, 158, angle);
    for (const x of [765, 858, 951, 1044]) kit.block(ctx, art, x, 326, 42, 38);
    kit.rounded(ctx, 0, 364, 1920, 236, 5, art.card, art.line);
    kit.shape(ctx, p => {
      for (let x = 0; x <= 1920; x += 48) {
        p.moveTo(x, 371);
        p.lineTo(x, 592);
      }
      for (const y of [390, 438, 486, 534, 582]) {
        p.moveTo(0, y);
        p.lineTo(1920, y);
      }
    }, {stroke: art.border, width: 2});
    const bracket = 1450 - kit.mod(time * 84, 420);
    const head = kit.motorTrace(ctx, art, {left: 103, right: 1810, y: 461, amplitude: 48, time, dots: true});
    for (const [x, y, target] of [[350, 188, 515], [1028, 277, 1110]]) {
      kit.shape(ctx, p => {
        p.moveTo(x, y);
        p.lineTo(x + 137, y);
        p.quadraticCurveTo(target, y, target, y + 45);
        p.lineTo(target, head(target));
      }, {stroke: art.navy, width: 5});
      kit.circle(ctx, target, head(target), 8, {fill: art.mid});
    }
    kit.window({...sheet, label: 36}, bracket - 221, bracket, 533);
    kit.shape(ctx, p => {
      p.moveTo(bracket - 114, 410);
      p.quadraticCurveTo(bracket, 282, 1421, 278);
      p.lineTo(1505, 278);
    }, {stroke: art.accent, width: 5});
    const progress = kit.mod(time * .68, 1);
    kit.circle(ctx, (1 - progress) * (bracket - 114) + progress * 1480,
      278 + 132 * (1 - progress) ** 2, 9, {fill: art.accent});
    kit.rounded(ctx, 1450, 189, 360, 156, 15, art.pale, art.navy);
    text('One number', 1630, 227, 42);
    kit.rounded(ctx, 1519, 264, 222, 48, 10, art.card, art.line);
    const bar = 1538 + 102 * (1 + Math.sin(time * 3)) / 2;
    kit.rounded(ctx, bar, 282, 82, 12, 6, art.band);
    text('Record', 182, 531, 40);
    text('Schematic', 110, 575, 36, 'left');
    if (stage >= 3) {
      const replay = 185 + 710 * kit.mod(elapsed / 3.8, 1);
      stroke(replay, 406, replay, 501, art.accentInk);
      kit.circle(ctx, replay, head(replay), 10, {fill: art.accent});
    }
    protect([0, 154, 1184, 364], [1418, 175, 1816, 348], [0, 365, 1920, 603]);
  });
})();


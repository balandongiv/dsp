(() => {
  'use strict';
  const {centre, colours, signed, box, circle, ease, mix} = WindowExamples;
  const mean = MotionKit.features(centre).mean;
  const pivotX = 960;
  const pivotY = 303;
  const x = value => pivotX + value * 352;

  MotionKit.wideScene('window-mean', ({ctx, art, text, stroke, time, stage, elapsed, protect}) => {
    const search = t => .041 * Math.cos(t * 2.4);
    const angle = stage === 1 ? search(time) : search(time - elapsed) * (1 - ease(elapsed / 1.4));
    const phase = time % 4.8;
    box(ctx, art, 150, 58, 626, 132, art.card, art.border, 11);
    stroke(186, 122, 744, 122, art.navy, 4);
    for (const [i, value] of centre.entries()) {
      const feedX = 240 + i * 148;
      const feedY = 122 - value * 24;
      stroke(feedX, 122, feedX, feedY, colours[i], 6);
      circle(ctx, feedX, feedY, 11 + (Math.floor(time * 3) % 4 === i ? 4 : 0), colours[i]);
    }
    text('Acceleration m/s²', 161, 20, 40, 'left');

    MotionKit.shape(ctx, triangle => {
      triangle.moveTo(pivotX, pivotY + 13);
      triangle.lineTo(pivotX - 77, 445);
      triangle.lineTo(pivotX + 77, 445);
      triangle.closePath();
    }, {fill: art.pale, stroke: art.navy, width: 6});
    box(ctx, art, pivotX - 110, 445, 220, 23, art.strong, art.navy, 6);

    ctx.save();
    ctx.translate(pivotX, pivotY);
    ctx.rotate(angle);
    box(ctx, art, -782, -13, 1564, 26, art.card, art.navy, 8);
    ctx.restore();
    for (const value of [-2, -1, 0, 1, 2]) {
      const beamY = pivotY + (x(value) - pivotX) * Math.tan(angle);
      text(signed(value), x(value), 233, 43);
      if (value === 0) continue;
      const i = centre.indexOf(value);
      const bob = 8 * Math.sin(phase * Math.PI * 2 / 4.8 - i * .65);
      const weightY = 105 + beamY + bob;
      stroke(x(value), beamY + 14, x(value), weightY - 28, art.navy, 5);
      box(ctx, art, x(value) - 53, weightY - 28, 106, 56, colours[i], art.navy, 11);
    }
    text('Equal share', 1500, 507, 40, 'right');
    if (stage >= 2 && elapsed > 1.4) text(mean + ' m/s²', 1752, 507, 58, 'right');
    protect([150, 0, 778, 192], [175, 211, 1760, 471], [1240, 474, 1760, 544]);
  });
})();

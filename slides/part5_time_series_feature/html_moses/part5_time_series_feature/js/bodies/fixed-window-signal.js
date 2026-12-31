(() => {
  'use strict';
  const {box, ease, trace} = WindowExamples;

  MotionKit.wideScene('fixed-window-signal', scene => {
    const {ctx, art, text, stroke, stage, time, elapsed, protect} = scene;
    const cut = stage >= 2 ? ease(elapsed / .8) : 0;
    const split = 20 * ease((cut - .72) / .28);
    protect([90, 102, 1832, 584]);
    ctx.translate(0, 18);
    box(ctx, art, 111 - split, 84, 877, 480, art.card, art.border);
    box(ctx, art, 988 + split, 84, 824, 480, art.card, art.border);
    const offset = (time * 2.25) % 8;
    trace(scene, {offset, top: 252, zero: 446, split, accent: stage >= 2});
    text('Acceleration m/s²', 162 - split, 135, 38, 'left');
    text('Sample index', 1744 + split, 135, 38, 'right');
    const tip = 124 + 343 * cut;
    ctx.save();
    ctx.setLineDash([12, 15]);
    stroke(988, 105, 988, 522, art.line, 4);
    ctx.restore();
    if (stage >= 2 && cut < 1) {
      MotionKit.shape(ctx, p => {
        p.moveTo(988, tip);
        p.lineTo(949, tip - 42);
        p.lineTo(949, tip - 100);
        p.lineTo(989, tip - 100);
        p.closePath();
      }, {
        fill: art.strong, stroke: art.navy, width: 5,
      });
      box(ctx, art, 949, tip - 146, 40, 46, art.navy, art.navy, 8);
    }
  });
})();

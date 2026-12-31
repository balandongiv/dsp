(() => {
  'use strict';
  const {centre, colours, signed, box, circle, ease, mix} = WindowExamples;
  const order = [2, 0, 3, 1];
  const ranked = [490, 740, 1130, 1440];
  const heights = [230, 249, 270, 291];
  const floor = 448;
  const midpoint = (centre[1] + centre[2]) / 2;

  function portrait(art, font, density, rank) {
    const canvas = document.createElement('canvas');
    canvas.width = Math.ceil(156 * density);
    canvas.height = Math.ceil(134 * density);
    const ctx = canvas.getContext('2d');
    ctx.scale(canvas.width / 156, canvas.height / 134);
    ctx.translate(78, 0);
    box(ctx, art, -40, 49, 80, 84, art.strong, art.navy, 17);
    circle(ctx, 0, 29, 23, art.navy);
    MotionKit.shape(ctx, path => {
      path.moveTo(-19, 28);
      path.quadraticCurveTo(-5, 31, 8, 17);
      path.quadraticCurveTo(17, 22, 19, 27);
      path.arc(0, 30, 19, -.15, Math.PI);
      path.closePath();
    }, {fill: art.card});
    for (const side of [-1, 1]) {
      MotionKit.shape(ctx, path => {
        path.moveTo(side * 34, 66);
        path.quadraticCurveTo(side * 61, 84, side * 62, 105);
        path.lineTo(side * 49, 109);
      }, {stroke: art.navy, width: 13});
    }
    box(ctx, art, -49, 81, 98, 53, colours[rank], art.navy, 8);
    for (const side of [-1, 1]) circle(ctx, side * 48, 107, 7, art.card);
    MotionKit.label({ctx, font}, signed(centre[rank]), 0, 107, {
      align: 'center', size: 40, color: rank === 2 ? art.navy : art.card,
    });
    return canvas;
  }

  MotionKit.wideScene('window-median', ({ctx, art, text, stroke, stage, time, protect, state, scale, sheet}) => {
    const phase = time % 6.2;
    const reach = ease((phase - .35) / 2.1);
    const exit = stage >= 2 ? ease((phase - 2.55) / 1.13) : 0;
    const returnToStart = ease((phase - 5.05) / 1.15);
    const ordered = reach * (1 - returnToStart);
    const apart = exit * (1 - returnToStart);
    protect([109, 75, 1810, 470]);
    box(ctx, art, 109, 75, 1701, 394, art.pale, art.border, 16);
    stroke(111, floor + 2, 1808, floor + 2, art.navy, 5);
    const density = scale * sheet.px;
    if (!state.portraits || state.density !== density) {
      state.portraits = centre.map((_, rank) => portrait(art, sheet.font, density * 1.12, rank));
      state.density = density;
    }

    for (const place of [0, 1, 3, 2]) {
      const rank = order[place];
      const outer = rank === 0 || rank === 3;
      const sway = 3 * Math.sin(phase * Math.PI * 2 / 6.2 + place);
      const spread = outer ? (rank === 0 ? -185 : 175) * apart : 0;
      const x = mix(305 + place * 411, ranked[rank], ordered) + spread + sway;
      const front = place === 2 ? 1 + .08 * Math.sin(Math.PI * ordered) : 1;
      const height = heights[rank] * front;
      const factor = height / 180;
      const motion = Math.sin(Math.PI * ordered) + (outer ? Math.sin(Math.PI * apart) : 0);
      const stride = Math.sin(phase * 16 + place) * 17 * motion;
      const feet = floor;
      const top = feet - height;
      const thigh = top + 122 * factor;
      for (const side of [-1, 1]) {
        const hip = x + side * 20 * factor;
        const shoe = x + side * (27 * factor + stride);
        const lift = Math.max(0, side * stride) * .4;
        stroke(hip, thigh, shoe, feet - 8 - lift, art.navy, 14 * factor);
        box(ctx, art, shoe - 12 * factor, feet - 11 - lift, 29 * factor, 11, art.navy, null, 4);
      }
      ctx.drawImage(state.portraits[rank], x - 78 * factor, top, 156 * factor, 134 * factor);
    }

    if (ordered > .96) text('Sorted values', 380, 118, 40);
    if (apart > .9) {
      text('Middle pair', 935, 118, 40);
      text('(−1 + 1) ÷ 2 = ' + midpoint, 935, 180, 44);
    }
  });
})();

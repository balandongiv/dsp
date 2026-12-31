(() => {
  'use strict';
  const {box, circle, ease} = WindowExamples;
  const width = 490;
  const pitch = 550;

  MotionKit.wideScene('fixed-window', ({ctx, art, text, stroke, stage, time, protect, state, sheet, scale}) => {
    const batch = (time + 2) % 12.6;
    const shift = batch < 2 ? -1700 * (1 - ease(batch / 2)) : Math.max(0, batch - 3.8) * 205;
    const density = scale * sheet.px;
    if (state.density !== density) {
      const cache = document.createElement('canvas');
      cache.width = Math.ceil(1704 * density);
      cache.height = Math.ceil(70 * density);
      const raster = cache.getContext('2d');
      raster.scale(cache.width / 1704, cache.height / 70);
      box(raster, art, 2, 2, 1700, 66, art.strong, art.navy, 33);
      state.belt = cache;
      state.density = density;
    }
    ctx.drawImage(state.belt, 108, 458, 1704, 70);
    for (let x = 180 - shift % 114; x < 1770; x += 114) {
      if (x > 149) stroke(x + 16, 474, x - 16, 510, art.line, 4);
    }
    ctx.save();
    ctx.beginPath();
    ctx.rect(110, 229, 1700, 230);
    ctx.clip();
    for (let group = 0; group < 3; group++) {
      const x = 165 + group * pitch - shift;
      if (x + width < 110) continue;
      const filling = group === 0 ? ease((batch - 2.96) / 0.72) : 1;
      box(ctx, art, x, 277 - 43 * (1 - filling), width, 21, art.pale, art.navy, 6);
      box(ctx, art, x, 295, width, 163, art.strong, art.navy, 12);
      for (let i = 0; i < 4; i++) {
        const at = x + 68 + i * 118;
        const arrival = group === 0 ? ease((batch - 2.16 - i * 0.21) / .55) : 1;
        if (arrival <= 0) continue;
        const y = 266 + 77 * arrival;
        circle(ctx, at, y, 36, group ? art.navy : art.line);
        if (arrival > .98 && at >= 166 && at <= 1754) {
          MotionKit.label({...sheet, ctx}, String(1 + group * 4 + i), at, y, {
            align: 'center', size: 40, color: art.card,
          });
        }
      }
      const center = x + width / 2;
      if (stage >= 2 && filling > .95 && center >= 166 && center <= 1754) {
        text('1 s', center, 414, 40);
      }
    }
    ctx.restore();
    stroke(164, 534, 654, 534, art.navy, 5);
    stroke(164, 529, 164, 534, art.navy, 5);
    stroke(654, 529, 654, 534, art.navy, 5);
    text('Block width N', 409, 580, 40);
    text('Sample index', 1760, 580, 40, 'right');
    if (stage >= 2) {
      text(4, 480, 112, 48);
      stroke(436, 151, 524, 151, art.navy, 5);
      text(4, 480, 191, 48);
      text('= 1 s', 558, 151, 54, 'left');
    }
    protect([108, 229, 1812, 606], [433, 76, 708, 204]);
  });
})();

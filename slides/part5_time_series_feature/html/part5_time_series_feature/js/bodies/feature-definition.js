(() => {
  'use strict';
  const {event, box, circle, ease, mix} = WindowExamples;
  const windowSize = 4;
  const lensX = 727;
  const printerX = 1424;
  const step = 206;
  const sampleX = index => 238 + index * step;

  MotionKit.wideScene('feature-definition', scene => {
    const {ctx, art, text, stroke, stage, time, elapsed, protect, state, sheet, scale} = scene;
    const phase = time % 6;
    const cycles = Math.max(0, Math.floor(time / 6) - Math.floor(Math.max(0, time - elapsed) / 6));
    const first = stage < 3 ? 2 : [2, 4, 0][cycles % 3];
    const samples = event.slice(first, first + windowSize);
    const peak = Math.max(...samples);
    const rise = ease((phase - .2) / 1.05);
    const press = stage >= 2 ? ease((phase - 1.4) / .8) : 0;
    const output = stage >= 2 ? ease((phase - 2.25) / .66) : 0;
    const clear = ease((phase - 4.8) / .8);
    protect([727, 28, 1798, 305], [108, 310, 1812, 476]);

    const y = 422;
    const density = scale * sheet.px;
    if (!state.strips || state.density !== density) {
      state.strips = new Map();
      state.density = density;
    }
    if (!state.strips.has(first)) {
      const strip = document.createElement('canvas');
      strip.width = Math.ceil(1710 * density);
      strip.height = Math.ceil(128 * density);
      const raster = strip.getContext('2d');
      raster.scale(strip.width / 1710, strip.height / 128);
      raster.translate(-105, -352);
      box(raster, art, 108, 355, 1704, 121, art.card, art.line);
      const left = sampleX(first) - step / 2;
      box(raster, art, left, 359, windowSize * step, 113, art.pale, null, 6);
      raster.strokeStyle = art.navy;
      raster.lineWidth = 5;
      MotionKit.line(raster, 150, y, 1770, y);
      for (const [index, value] of event.entries()) {
        const x = sampleX(index);
        const ink = value ? art.accent : art.line;
        const peakY = y - value * 8;
        if (value) {
          raster.strokeStyle = ink;
          raster.lineWidth = 6;
          MotionKit.line(raster, x, y, x, peakY);
        }
        circle(raster, x, peakY, 9, ink);
      }
      state.strips.set(first, strip);
    }
    ctx.drawImage(state.strips.get(first), 105, 352, 1710, 128);
    text('Acceleration m/s²', 111, 318, 36, 'left');
    text('Sample index', 702, 318, 36, 'right');
    const focus = Math.floor(time * 3) % event.length;
    circle(ctx, sampleX(focus), y - event[focus] * 8, 13, event[focus] ? art.accent : art.line);
    for (let index = 0; index < event.length; index++) text(index + 1, sampleX(index), 453, 34);

    const top = 27;
    const baseline = top + 192;
    box(ctx, art, lensX, top, 620, 278, art.card, art.navy, 40);
    stroke(lensX + 550, top + 252, lensX + 627, top + 281, art.navy, 27);
    stroke(lensX + 551, top + 252, lensX + 627, top + 281, art.line, 15);
    stroke(lensX + 43, baseline, lensX + 577, baseline, art.navy, 4);
    ctx.save();
    ctx.globalAlpha = rise * (1 - clear);
    for (const [j, value] of samples.entries()) {
      const x = lensX + 90 + 146 * j;
      const at = baseline - 28 * value * rise;
      const ink = value ? art.accent : art.line;
      stroke(x, baseline, x, at, ink, 8);
      circle(ctx, x, at, 14, ink);
      text(first + j + 1, x, baseline + 42, 37);
    }
    const bar = mix(top + 34, baseline - 28 * peak - 16, press);
    box(ctx, art, lensX + 48, bar - 8, 524, 9, art.accent, null, 3);
    ctx.restore();

    box(ctx, art, printerX, 65, 374, 189, art.strong, art.navy, 23);
    box(ctx, art, printerX + 22, 90, 330, 78, art.pale, art.line, 12);
    text('Feature', printerX + 182, 129, 42);
    circle(ctx, printerX + 316, 129, 11, output > clear ? art.accent : art.line);
    box(ctx, art, printerX + 29, 183, 316, 31, art.navy, null, 14);
    const amount = 128 * output * (1 - clear);
    if (amount > 0) {
      box(ctx, art, printerX + 46, 199, 282, amount, art.card, art.navy, 5);
      if (amount >= 96) text(peak + ' m/s²', printerX + 187, 199 + amount / 2, 57);
    }
  });
})();

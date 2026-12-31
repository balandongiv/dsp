(() => {
  'use strict';
  const {box, ease, trace} = WindowExamples;

  MotionKit.wideScene('moving-window-signal', scene => {
    const {ctx, art, text, stroke, stage, time, elapsed, state, protect} = scene;
    const mode = state.mode;
    const offset = (time * 1.95) % 8;
    const end = mode === 2 ? [0, 2, 4] : [0, 4];
    const active = Math.min(end.length - 1, Math.floor(offset / (8 / end.length)));
    protect([109, 84, 1811, 475]);
    box(ctx, art, 109, 84, 1702, 391, art.card, art.border);
    const sampleX = index => 280 + index * 202;
    const halfStep = (sampleX(1) - sampleX(0)) / 2;
    if (mode === 2 && stage > 1) {
      const left = sampleX(2) - halfStep;
      const right = sampleX(5) + halfStep;
      box(ctx, art, left, 150, right - left, 156, art.accentSoft, null, 2);
    }
    text('Acceleration m/s²', 154, 125, 38, 'left');
    text('Sample index', 1765, 125, 36, 'right');
    const plot = {...scene, text: (value, at, y, size) => {
      const tick = at === 153;
      const offsetY = tick ? (value === '−1' ? 8 : value === 0 ? -5 : 0) : 0;
      text(value, at, y + offsetY, tick ? 34 : size);
    }};
    const x = trace(plot, {offset, top: 156, zero: 261});
    for (const [row, first] of end.entries()) {
      if (row >= stage) continue;
      const last = first + 3;
      const y = 354 + 47 * row;
      const left = x(first) - 57;
      const width = x(last) + 57 - left;
      const length = row === stage - 1 ? ease((elapsed + .35) / .52) : 1;
      const right = left + width * length;
      const whole = first <= 3 && last >= 4;
      const color = whole ? art.accent : art.line;
      if (row === active) box(ctx, art, left, y - 15, width, 29, whole ? art.accentSoft : art.pale, null, 7);
      stroke(left, y - 14, left, y, color, 6);
      stroke(left, y, right, y, color, 6);
      stroke(right, y - 14, right, y, color, 6);
      const labelAtRight = last < 6;
      const labelX = labelAtRight ? left + width + 31 : left - 31;
      text((first + 1) + '–' + (last + 1), labelX, y, 34, labelAtRight ? 'left' : 'right');
    }
  }, api => {
    const state = {mode: 2};
    state.dispose = MotionKit.sampleControls(api, ['2', '4'], index => {
      state.mode = 2 + 2 * index;
    });
    api.slide.querySelectorAll('.sample-choice').forEach(button => {
      button.setAttribute('aria-label', button.textContent + ' samples per window advance');
    });
    return state;
  });
})();

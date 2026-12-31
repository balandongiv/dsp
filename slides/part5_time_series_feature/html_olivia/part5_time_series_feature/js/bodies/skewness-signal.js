(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('skewness-signal', ({ctx, art, text, stroke, protect, stage, time, elapsed, state, sheet}) => {
    protect([108, 150, 1812, 598]);
    const rows = [Signals.A, Signals.B, Signals.C];
    const names = ['A smooth', 'B two impacts', 'C one-sided'];
    text('Acceleration m/s²', 1618, 175);
    const clipped = state.clipped;
    const end = time * 1.6;
    for (const [i, values] of rows.entries()) {
      const top = 150 + 150 * i;
      const samples = i === 1 && clipped ? values.map(v => Math.max(v, -2)) : values;
      kit.card(ctx, art, 108, top, 1704, 146);
      text(names[i], 130, top + 73, 36, 'left');
      kit.stems(sheet, {x: 405, w: 745, y: top, h: 146}, samples, end, {
        min: -5, max: 5, accent: j => Math.abs(values[j]) === 4,
      });
      if (i === 1 && clipped) stroke(405, top + 106, 1150, top + 106, art.accent, 2);
      stroke(1210, top, 1210, top + 146, art.navy, 2);
      for (let bin = -5; bin <= 5; bin++) {
        const count = samples.filter(v => Math.round(v) === bin).length;
        ctx.fillStyle = Math.abs(bin) === 4 ? art.accent : art.mid;
        ctx.fillRect(1212, top + 69 - bin * 16, count * 55, 14);
      }
      const skew = kit.features(samples).skewness;
      text(Math.abs(skew) < 0.001 ? '0' : '+' + skew.toFixed(2), 1700, top + 73, 56);
    }
  }, api => {
    const state = {};
    state.dispose = kit.sampleControls(api, ['Original', '−2 m/s²'], i => { state.clipped = i === 1; });
    state.step = n => {
      if (n <= 2 || !state.started) api.slide.querySelectorAll('.sample-choice')[Number(n > 1)].click();
      state.started = true;
    };
    return state;
  });
})();

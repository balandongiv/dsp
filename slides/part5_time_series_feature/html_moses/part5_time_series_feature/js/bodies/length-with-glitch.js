(() => {
  'use strict';
  const kit = MotionKit;
  kit.wideScene('length-with-glitch', ({ctx, art, text, stroke, stage, time, elapsed, state, sheet, protect}) => {
    const clock = kit.mod(time / 5, 1);
    const selected = state.short;
    const progress = kit.clamp((time - state.changed) / 1.3, 0, 1);
    const span = selected ? 1 - 0.9 * progress : 0.1 + 0.9 * progress;
    const x = 190;
    const width = 1160;
    const center = x + width / 2;
    text('RMS in m/s²', 1590, 50);
    text('Same glitch', 1320, 112);
    text('Time in s', 1215, 578);
    for (const row of [0, 1]) {
      const y = 149 + row * 236;
      const count = row ? Math.round(10000 * span) : 10000;
      const start = 5000 - Math.floor(count / 2);
      const box = {x, y, w: width, h: 165};
      kit.card(ctx, art, x, y, width, 165);
      kit.recordTrace(sheet, state, box, start, count);
      stroke(center, y, center, y + 125, art.accent, 6);
      stroke(x + width * clock, y, x + width * clock, y + 165, art.navy, 4);
      text('25', 145, y);
      text('−8', 145, y + 165);
    }
    kit.window(sheet, center - 58, center + 58, 326);
    stroke(center - 58, 326, x, 377, art.line);
    stroke(center + 58, 326, x + width, 377, art.line);
    stroke(1460, 166, 1790, 166, art.navy, 6);
    text('0', 1460, 119);
    text('30', 1790, 119);
    for (const value of [6.3, 27.2]) {
      const pos = 1460 + value * 11;
      stroke(pos, 154, pos, 189, art.mid, 7);
      text(value, pos, 199, 44);
    }
    const k = selected ? 27.2 : 6.3;
    kit.circle(ctx, 1460 + k * 11, 166, 14, {fill: art.accent});
    text('K', 1620, 119);
    state.time = time;
    protect([108, 119, 1370, 600], [1430, 25, 1812, 225]);
  }, api => {
    const state = {changed: -2, time: 0};
    state.dispose = kit.sampleControls(api, ["10,000", "1,000"], i => {
      if (state.short !== (i === 1)) state.changed = state.time;
      state.short = i === 1;
    });
    state.step = n => {
      if (n <= 2 || !state.started) api.slide.querySelectorAll(".sample-choice")[Number(n > 1)].click();
      if (!state.started) state.changed = -2;
      state.started = true;
    };
    return state;
  });
})();

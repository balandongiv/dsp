// composition: A descending guide selects the tallest peak inside expanding brackets.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('pick-dominant', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const {x, y} = plot('Amplitude (units)', 2, h * .22, h - 4 * L);
      const p = stage === 1 ? ramp() : 1;
      const q = stage === 2 ? ramp() : 0;
      const winner = peaks.reduce((a, b) => a.a > b.a ? a : b);
      const level = mix(y(2) - L, y(winner.a), q);
      const left = x(3 - p * 3);
      const right = x(8 + p * 2);
      span(left, right, y(0) - L * .5, s.mid);
      for (const {a, f, color} of peaks) {
        line(x(f), y(0), x(f), y(a * p), color, .2);
        dot(x(f), y(a * p), color);
      }
      if (stage === 2) {
        line(left, level, right, level, s.ink, .06, d.DASH);
        const v = mix(level, y(0), ramp(1, 1));
        dot(x(winner.f), v, s.orange);
        if (v === y(0)) tag(winner.f + ' Hz', x(winner.f) + 2 * L, v - L, s.blue);
      }
      dot(mix(left, right, d.loop(t, 4) / 4), level, s.mid, .13);
    },
  });
})();

// composition: An extended recording narrows two bins into taller equal-area rectangles.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('read-density', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const p = stage === 1 ? ramp(0, 2) : 1;
      const width = 1 / (1 + p);
      const rise = stage === 3 ? ramp() : 0;
      const {x, y} = plot('PSD (units²/Hz)', 4, h * .35, h - 5.2 * L);
      wave(d.Records.A.fn, h * .1, h * .018, s.blue, 2, .5 + p / 2);
      const cursor = d.loop(t, 4) / 4;
      dot(L + (w - 2 * L) * cursor, h * .1 - h * .018 * d.Records.A.fn(2 * cursor), s.ink);
      for (const [i, {f, a, color}] of peaks.entries()) {
        const power = a * a / 2;
        const height = power / mix(1, width, rise);
        const left = x(f - width / 2);
        const right = x(f + width / 2);
        const c = s.ctx;
        c.fillStyle = i ? s.soft : s.pale;
        c.fillRect(left, y(height), right - left, y(0) - y(height));
        c.strokeStyle = color;
        c.strokeRect(left, y(height), right - left, y(0) - y(height));
        span(left, right, y(height) - L * .35, color);
        const q = stage === 1 ? 0 : stage === 2 ? ramp(1 - i, .8) : 1;
        if (rise < .8) {
          const u = mix(x(f), w * (.25 + i * .5), q);
          const v = mix(y(height) - L, h - L, q);
          tag(q === 1 ? power + ' ÷ ' + width + ' Hz' : power + ' units²', u, v, color);

        } else {
          tag(+height.toFixed(2) + ' units²/Hz', x(f) + (i ? -1 : 1) * 3.3 * L, y(height), color);
        }
      }
    },
  });
})();

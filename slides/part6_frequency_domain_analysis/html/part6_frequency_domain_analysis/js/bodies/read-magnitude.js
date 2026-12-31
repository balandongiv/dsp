// composition: Two moving wave tips send crest measurements to a common scale.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('read-magnitude', {
    
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const {x, y} = plot('Amplitude (units)', 2, h * .56, h - 3.45 * L);
      const p = d.loop(t, 2) / 2;
      tag('Slowed playback', w / 2, L);
      for (const [i, {fn, a, f, color}] of peaks.entries()) {
        const centre = h * (.17 + i * .17);
        const height = h * .065;
        wave(fn, centre, height / a, color, 1, p);
        const q = stage === 2 ? ramp(0, 1.2) : 0;
        const u = mix(L * 1.6, x(f), q);
        const v = mix(centre, y(0), q);
        const top = mix(centre - height, y(a), q);
        line(u, v, u, top, color, .15);
        dot(u, top, color);
        if (q === 1) tag(a, u + L, top, color);
      }
    },
  });
})();

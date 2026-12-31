// composition: Sliding scale cards change the heights at two fixed frequencies.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('three-questions', {
    controls: [{type: 'choice', label: 'Scale', options: ['Magnitude', 'Power', 'Density'], value: 'Magnitude'}],
    step(stage, api) {
      api.manual = false;
    },
    change(api) {
      api.manual = true;
    },
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L} = s;
      const {line, dot, tag, span, plot, wave, peaks, ramp, mix} = SpectrumDrawing(s, t, since);

      const names = ['Magnitude', 'Power', 'Density'];
      const units = ['units', 'units²', 'units²/Hz'];
      const selected = names.indexOf(api.values.Scale);
      const cycle = d.loop(since, 6) / 2;
      const index = stage === 3 || api.manual ? Math.max(0, selected) : Math.floor(cycle);
      const p = stage === 3 || api.manual ? 1 : d.ease((cycle % 1) * 4);
      const prior = (index + 2) % 3;
      const base = h - 3 * L;
      const top = h * .33;
      tag('0.5 Hz bins', w / 2, L);
      for (let i = 0; i < 3; i++) {
        const u = w * (i + .5) / 3;
        const v = h * .22 + (index === i ? (1 - p) * L : 0);
        if (stage === 3 || index === i) tag(names[i], stage === 3 ? u : w / 2, v, s.blue);
      }
      line(L, base, w - L, base, s.ink);
      for (const [i, {a, f, color}] of peaks.entries()) {
        const values = [a, a * a / 2, a * a];
        const u = w * f / 10;
        const size = mix(values[prior], values[index], p);
        const v = base - (base - top) * size / 4;
        if (i || stage > 1) {
          line(u, base, u, v, color, .24);
          dot(u, v, color, .21 + .04 * Math.sin(t * 3));
          tag(values[index] + ' ' + units[index], u, v - L, color);
        }
        span(u - w * .025, u + w * .025, base + .4 * L, color);
        tag(f + ' Hz', u, base + 1.5 * L);
      }
    },
  });
})();

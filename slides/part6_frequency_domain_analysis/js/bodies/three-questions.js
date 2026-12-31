// composition: Three scale tabs spread above a single two-line spectrum.
(() => {
  'use strict';
  const d = DspKit;
  const names = ['Magnitude', 'Power', 'Density'];
  Scene.register('three-questions', {
    controls: [{type: 'choice', label: 'Scale', options: names, value: names[0]}],
    step(stage, api) {
      api.manual = false;
      api.setValue('Scale', names[0]);
    },
    change(api) {
      api.manual = true;
    },
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L, ctx: c} = s;
      const {line, dot, tag, span, peaks, ramp, mix} = SpectrumDrawing(s, t, since);
      const cycle = d.loop(since, 6) / 2;
      const automatic = stage < 3 && !api.manual;
      const index = automatic ? Math.floor(cycle) : Math.max(0, names.indexOf(api.values.Scale));
      const p = automatic ? d.ease((cycle % 1) * 4) : 1;
      const spread = stage === 3 ? ramp(0, .5) : 0;
      if (automatic && api.values.Scale !== names[index]) api.setValue('Scale', names[index]);
      const base = h - 2.65 * L;
      const top = 4.8 * L;
      const width = 1 / 2;
      tag(width + ' Hz bins', w / 2, L);
      for (let i = 0; i < names.length; i++) {
        const active = i === index;
        const x = mix(w / 2, w * (i + .5) / 3, spread);
        const y = 2.65 * L + (automatic ? (1 - p) * .45 * L : 0);
        if (!active && spread < 1) continue;
        const box = {x: x - w * .148, y: y - .65 * L, w: w * .296, h: 1.3 * L};
        d.card(s, box, {fill: active ? 'mid' : 'pale'});
        d.label(s, box, names[i], x, y, {color: active ? s.card : s.grey});
      }
      line(L, base, w - L, base, s.ink, .08);
      for (const [i, {a, f, color}] of peaks.entries()) {
        const power = a * a / 2;
        const values = [a, power, power / width];
        const u = w * f / 10;
        const size = mix(values[(index + 2) % 3], values[index], p);
        const v = base - (base - top) * size / 4;
        if (i || stage > 1) {
          line(u, base, u, v, color, .24);
          dot(u, v, color, .2);
          dot(u, mix(v, base, (1 - Math.cos(t * 2.4)) / 2), s.card, .075);
          const units = [a === 1 ? 'unit' : 'units', 'units²', 'units²/Hz'];
          if (p === 1) tag(values[index] + ' ' + units[index], u, v - 1.15 * L, color);
        }
        span(u - w * .025, u + w * .025, base + .4 * L, color);
        tag(f + ' Hz', u, base + 1.6 * L);
      }
    },
  });
})();

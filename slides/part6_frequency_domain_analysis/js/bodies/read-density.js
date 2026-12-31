// composition: A second wave interval compresses two bins while their areas stay constant.
(() => {
  'use strict';
  const d = DspKit;
  Scene.register('read-density', {
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const {w, h, label: L, ctx: c} = s;
      const {line, dot, tag, span, wave, peaks, ramp} = SpectrumDrawing(s, t, since);
      const p = stage === 1 ? ramp(0, 2) : 1;
      const width = 1 / (1 + p);
      const base = h - 3.15 * L;
      const top = h * .25;
      const x = f => w * (.12 + .08 * f);
      const y = value => base - (base - top) * value / 4;
      const cursor = d.loop(t, 4) / 4;
      const mid = 1.45 * L;
      const gain = .25 * L;
      if (stage === 1) wave(d.Records.A.fn, mid, gain, s.blue, 2, .5 + p / 2);
      const time = cursor * (1 + p);
      if (stage === 1) dot(L + (w - 2 * L) * time / 2, mid - gain * d.Records.A.fn(time), s.ink);
      tag('PSD (units²/Hz)', w / 2, stage === 1 ? 2.65 * L : 1.3 * L);
      for (const value of [0, 2, 4]) {
        line(x(0), y(value), x(10), y(value), value ? s.grid : s.ink, .06);
        tag(value, x(0) - L, y(value));
      }
      line(x(0), top, x(0), base, s.ink, .07);
      tag('Frequency (Hz)', w / 2, base + 2.3 * L);
      for (const f of [0, 3, 8, 10]) tag(f, x(f), base + L);
      for (const [i, {f, a, color}] of peaks.entries()) {
        const power = a * a / 2;
        const rise = stage === 3 ? ramp(0, 1) : 0;
        const height = power / width;
        const left = x(f - width / 2);
        const right = x(f + width / 2);
        c.fillStyle = i ? s.soft : s.pale;
        c.fillRect(left, y(height), right - left, base - y(height));
        if (stage === 3) {
          const level = y(power + (height - power) * rise);
          c.fillStyle = color;
          c.save();
          c.globalAlpha = .25;
          c.fillRect(left, level, right - left, base - level);
          c.restore();
          line(left, level, right, level, color, .12);
        }
        c.strokeStyle = color;
        c.lineWidth = .1 * L;
        c.strokeRect(left, y(height), right - left, base - y(height));
        span(left, right, y(height) - .4 * L, color);
        const divide = stage > 2 || (stage === 2 && since >= 1 - i);
        const formula = power + ' ÷ ' + width;
        const side = i ? x(f) - 4.2 * L : x(f) + 4.2 * L;
        const level = y(i ? .65 : 3);
        tag(divide ? formula : power + ' units²', side, level, color);
        if (stage === 3 && rise === 1) {
          const text = height + (height === 1 ? ' unit²/Hz' : ' units²/Hz');
          tag(text, side, level - 1.55 * L, color);
        }
        const scan = base - (base - y(height)) * cursor;
        dot((left + right) / 2, scan, color);
      }
    },
  });
})();
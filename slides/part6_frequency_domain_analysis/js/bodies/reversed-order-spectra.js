// composition: Two opposite reading orders feed a single spectrum with overlaid thin stems.
(() => {
  'use strict';
  const d = DspKit;
  const {samples, reversed, fs} = d.Records.L;
  const orders = [samples, reversed];
  const spectra = orders.map(data => d.amplitude(data, fs));
  const selector = 'Reverse record';

  Scene.register('reversed-order-spectra', {
    controls: [{type: 'choice', label: selector, options: ['Original', 'Reversed'], value: 'Original'}],
    step(stage, api) {
      api.setValue(selector, stage === 2 ? 'Reversed' : 'Original');
    },
    draw(api, t) {
      const s = api.surface;
      const {w, h, label: u, ctx: c} = s;
      const active = Number(api.values[selector] === 'Reversed');
      const full = {x: 0, y: 0, w, h};
      const left = 2.7 * u;
      const wide = w > 25 * u;
      const width = (wide ? w * 0.54 : w) - left - 1.15 * u;
      const x = p => left + p * width;
      const text = (value, px, py, color) => d.label(s, full, value, px, py, {color});
      const line = (x1, y1, x2, y2, color, size) => {
        c.strokeStyle = color;
        c.lineWidth = size;
        c.beginPath();
        c.moveTo(x1, y1);
        c.lineTo(x2, y2);
        c.stroke();
      };
      d.card(s, {x: 2, y: 2, w: w - 4, h: h - 4});
      text('Slowed playback', x(0.5), u);
      const lanes = wide ? h - 4.6 * u : (h - 7.2 * u) * 0.58;
      const gap = 1.25 * u;
      const lane = (lanes - gap) / 2;
      const front = d.loop(t, 4) / 4;
      orders.forEach((data, row) => {
        const y = 1.8 * u + (row + 0.5) * lane + row * gap;
        const scale = lane * 0.44;
        line(left, y, x(1), y, s.steel, 1);
        line(left, y - scale, left, y + scale, s.steel, 1);
        for (const v of [-1, 1]) text(String(v).replace('-', '−'), left - 1.3 * u, y - v * scale);
        if (row && api.stage < 2 && !active) return;
        const selected = row === active;
        const count = data.length;
        const trace = (start, end, color, alpha) => {
          c.save();
          c.globalAlpha = alpha;
          c.strokeStyle = color;
          c.lineWidth = u * 0.12;
          c.beginPath();
          for (let i = start; i <= end; i++) c.lineTo(x(i / count), y - data[i] * scale);
          c.stroke();
          c.restore();
        };
        const end = Math.floor(front * count);
        for (const part of [0, 1]) {
          const start = part * fs;
          const stop = start + fs - 1;
          const color = part === row ? s.blue : s.orange;
          c.setLineDash(part === row ? [] : [0.37 * u, 0.14 * u]);
          trace(start, stop, color, selected ? 0.3 : 0.8);
          if (selected && end >= start) trace(start, Math.min(stop, end), color, 1);
        }
        c.setLineDash([]);
        if (selected) {
          c.fillStyle = s.deep;
          c.beginPath();
          c.arc(x(end / count), y - data[end] * scale, 0.28 * u, 0, Math.PI * 2);
          c.fill();
        }
      });
      const axis = 1.8 * u + lanes;
      for (const v of [0, 1, 2]) text(String(v), x(v / 2), axis + 0.6 * u);
      text('Time (s)', x(0.5), axis + 1.85 * u);
      const base = h - 2.9 * u;
      const height = wide ? base - 2.35 * u : base - axis - 4.25 * u;
      const origin = wide ? w * 0.54 + 1.6 * u : left;
      const freq = v => origin + (w - 1.15 * u - origin) * v / 25;
      line(origin, base, freq(25), base, s.steel, 1);
      line(origin, base, origin, base - height, s.steel, 1);
      for (const v of [0, 1]) text(String(v), origin - 1.4 * u, base - v * height);
      for (const v of [0, 5, 10, 15, 20, 25]) text(String(v), freq(v), base + 0.8 * u);
      text('Frequency (Hz)', freq(12.5), h - 0.9 * u);
      text('Amplitude (units)', freq(12.5), base - height - 1.2 * u);
      spectra.forEach(({freqs, values}, row) => {
        if (row && api.stage < 2 && !active) return;
        const growth = row === 0 && (api.stage === 2 || active) ? 1 : d.ramp(api.since, 4, 0.8);
        if (!growth) return;
        const pitch = freq(freqs[1]) - freq(freqs[0]);
        for (let i = 0; i < freqs.length && freqs[i] <= 25; i++) {
          const px = freq(freqs[i]);
          const top = base - values[i] * height * growth;
          const color = freqs[i] < 12.5 ? s.blue : s.orange;
          const offset = pitch * 0.19;
          const stemX = px + (row ? offset : -offset);
          const width = Math.min(pitch * 0.3, u * 0.1);
          line(stemX, base, stemX, top, row ? s.deep : color, width);
        }
      });
    },
  });
})();

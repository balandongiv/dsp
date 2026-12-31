// composition: Paired traces hand two spectrum heights to fixed, ordered slots.
(() => {
  'use strict';
  const {d, wave, stem, line} = G61;
  const record = d.Records.A;
  const spectrum = d.amplitude(record.samples, record.fs);
  const frequencies = [3, 8];
  const heights = frequencies.map(f => Math.round(spectrum.values[spectrum.freqs.indexOf(f)]));
  const axes = {x: [0, 10, [0, 3, 8, 10], 'Frequency (Hz)'], y: [0, 2, [0, 2], 'Amplitude (units)']};

  Scene.register('feature-two-heights', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const wide = s.w >= 600 && s.w >= 20 * l;
      const outer = 0.5 * l;
      const left = {x: outer, y: outer, w: wide ? s.w * 0.39 : s.w - l, h: wide ? s.h - l : 5.25 * l};
      const right = {
        x: wide ? left.x + left.w + outer : outer,
        y: wide ? outer : left.y + left.h + 0.18 * l,
        w: wide ? s.w - left.w - 1.5 * l : left.w,
        h: 0,
      };
      const vectorY = s.h - 3.9 * l;
      right.h = vectorY - right.y - 0.15 * l;
      d.card(s, left);
      d.card(s, right);
      d.label(s, left, 'Slowed playback', left.x + left.w / 2, left.y + 0.75 * l);
      const y = left.y + (left.h + 1.75 * l) / 2;
      const span = left.w - l;
      const amplitude = (left.h - 2.2 * l) / 4;
      const playhead = d.loop(t, 3 * record.seconds) / (3 * record.seconds);
      const gain = stage === 1 ? 1 : Math.round(100 * (1 - d.ramp(since, 0, 1.4))) / 100;
      line(s, [[left.x + outer, y], [left.x + left.w - outer, y]], s.grid, 0.05, d.DASH);
      wave(s, left.x + outer, y, span, amplitude, record.parts[0], playhead, s.blue, [], 144);
      if (gain > 0) {
        wave(s, left.x + outer, y, span, amplitude, p => gain * record.parts[1](p),
          playhead, s.orange, d.DASH, 144);
      }
      const chart = d.axes(s, right, axes);
      const growth = stage === 1 ? d.ramp(since, 3 * record.seconds, 0.65) : 1;
      const arrival = stage === 1 ? d.ramp(since, 3 * record.seconds + 0.65, 0.55) : 1;
      const vector = {...right, y: vectorY, h: s.h - vectorY - outer};
      d.label(s, vector, 'Feature vector', vector.x + vector.w / 2, vector.y + 0.6 * l);
      const slotWidth = Math.min(9.5 * l, vector.w / 2 - 0.4 * l);
      frequencies.forEach((f, i) => {
        const color = i === 0 ? s.blue : s.orange;
        const height = heights[i] * (i === 0 ? 1 : gain);
        const x = vector.x + vector.w * (0.25 + 0.5 * i);
        const slot = {x: x - slotWidth / 2, y: vector.y + 1.3 * l, w: slotWidth, h: 2.1 * l};
        stem(s, chart, f, growth * height, color, i);
        d.card(s, slot);
        d.label(s, slot, f + ' Hz height', x, slot.y + 0.52 * l, {color});
        if (growth === 1) {
          const value = {...slot, y: slot.y + 1.02 * l, h: 1.08 * l};
          s.ctx.save();
          s.ctx.globalAlpha *= 0.15 + 0.85 * arrival;
          d.label(s, value, String(height), x, value.y + 0.56 * l, {color});
          s.ctx.restore();
        }
      });
    },
  });
})();

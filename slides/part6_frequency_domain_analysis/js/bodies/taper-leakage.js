(() => {
  'use strict';
  const d = DspKit;
  const record = d.Records.E;
  const key = 'Weight';
  const options = ['Rectangular', 'Hann'];
  const samples = record.samples(10.5);
  const weights = d.weights('hann', samples.length);
  const raw = d.dft(samples);
  const tapered = d.dft(samples.map((value, i) => value * weights[i]));
  const sum = weights.reduce((total, value) => total + value, 0);
  function amplitudeAt(f, blend) {
    const re = raw.re[f] * (1 - blend) + tapered.re[f] * blend;
    const im = raw.im[f] * (1 - blend) + tapered.im[f] * blend;
    return 2 * Math.hypot(re, im) / (samples.length * (1 - blend) + sum * blend);
  }
  const bins = Array.from({length: 11}, (_, i) => i + 6);

  Scene.register('taper-leakage', {
    controls: [{type: 'choice', label: key, options, value: options[0]}],
    setup(api) {
      api.spectra = ['rect', 'hann'].map(window => d.amplitude(samples, record.fs, {window}).values);
    },
    step(stage, api) {
      api.setValue(key, options[Number(stage >= 2)]);
      api.manual = false;
    },
    change(api) {
      api.manual = true;
    },
    draw(api, t) {
      const s = api.surface;
      const {w, h, label} = s;
      const c = s.ctx;
      c.lineJoin = c.lineCap = 'round';
      const narrow = w < 600;
      const box = {x: 0, y: 0, w, h};
      const gap = label * 0.2;
      const split = narrow ? h * 0.44 : w * 0.425;
      d.card(s, {x: gap, y: gap, w: narrow ? w - 2 * gap : split - gap, h: narrow ? split - gap : h - 2 * gap});
      const x0 = narrow ? gap : split + gap;
      const y0 = narrow ? split + gap : gap;
      d.card(s, {x: x0, y: y0, w: w - x0 - gap, h: h - y0 - gap});
      const hann = api.values[key] === options[1];
      const blend = hann ? (api.stage === 2 && !api.manual ? d.ramp(api.since, 0, 1.5) : 1) : 0;
      const weight = j => 1 + blend * (weights[j] - 1);
      const stroke = label * 0.1;
      const cursor = d.loop(t, 3) / 3;
      const growth = api.stage === 1 && !api.manual ? d.ramp(api.since, 3, 0.65) : 1;
      const left = label * 1.1;
      const span = (narrow ? w : w * 0.42) - left * 2;
      const mid = narrow ? split / 2 - label * 0.55 : h * 0.42;
      const amp = Math.min(mid - label * 1.85, h - mid - label * 4.15);
      function line(x, y, u, v, color, width = 1) {
        c.beginPath();
        c.moveTo(x, y);
        c.lineTo(u, v);
        c.strokeStyle = color;
        c.lineWidth = Math.max(stroke, width);
        c.stroke();
      }
      function dot(x, y, color, radius = 3) {
        c.beginPath();
        c.arc(x, y, radius, 0, Math.PI * 2);
        c.fillStyle = color;
        c.fill();
      }
      d.plate(s, 'Slowed playback', narrow ? w * 0.33 : left + span / 2, label);
      const legend = narrow ? label : mid + amp + label * 3.1;
      const keyX = narrow ? w * 0.79 : left + span / 2;
      line(keyX - label * 3.25, legend, keyX - label * 2.15, legend, s.teal, stroke * 1.3);
      d.plate(s, 'Weight', keyX, legend);
      line(left, mid, left + span, mid, s.grid);
      for (const p of [0, 0.5, 1]) {
        d.label(s, box, String(p), left + p * span, mid + amp + label * 0.77);
      }
      d.plate(s, 'Time (s)', left + span / 2, mid + amp + label * 1.97);
      const tip = left + span * cursor;
      line(tip, mid - amp, tip, mid + amp, s.orange, 2);
      function drawWave(weighted, until, color, width) {
        c.beginPath();
        let y;
        const last = until * samples.length;
        for (let i = 0; i <= Math.ceil(last); i++) {
          const pos = Math.min(i, last);
          const j = Math.floor(pos);
          const value = k => k === samples.length ? 0 : samples[k] * (weighted ? weight(k) : 1);
          const a = value(j);
          y = mid - amp * (a + (pos - j) * (value(Math.min(j + 1, samples.length)) - a));
          c.lineTo(left + span * pos / samples.length, y);
        }
        c.strokeStyle = color;
        c.lineWidth = Math.max(stroke, width);
        c.stroke();
        if (until < 1) dot(tip, y, color, width + 1.5);
      }
      if (growth || hann) drawWave(false, 1, s.grid, 1.5);
      if (hann) drawWave(false, cursor, s.edge, 1.5);

      drawWave(hann, cursor, s.blue, stroke * 1.55);
      c.setLineDash([stroke * 2, stroke]);
      c.beginPath();
      for (let i = 0; i < samples.length; i++) {
        c.lineTo(left + span * i / samples.length, mid - amp * weight(i));
      }
      c.strokeStyle = s.teal;
      c.lineWidth = stroke * 1.3;
      c.stroke();
      c.setLineDash([]);

      const start = narrow ? label * 2.55 : w * 0.425 + label * 2.7;
      const end = w - label * 1.45;
      const top = narrow ? split + label * 2.3 : label * 2.25;
      const base = h - label * 3.1;
      const X = f => start + (end - start) * (f - 6) / 10;
      const Y = a => base - (base - top) * a;
      d.plate(s, 'Amplitude (units)', X(11), top - label * 1.23);
      d.plate(s, 'Frequency (Hz)', X(11), h - label * 0.95);
      for (const a of [0, 0.5, 1]) {
        line(start, Y(a), end, Y(a), s.grid);
        d.label(s, box, String(a), start - label * 1.3, Y(a));
      }
      const clock = d.loop(api.since, 5.4);
      const pair = Math.floor(clock / 1.8);
      const travel = d.ramp(clock % 1.8, 0, 0.6);
      const focus = api.stage === 3;
      for (const f of bins) {
        const x = X(f);
        if (f % 2 === 0) d.label(s, box, String(f), x, base + label * 0.87);
        if (!growth) continue;
        if (hann) {
          const y = Y(api.spectra[0][f]);
          c.setLineDash([3, 3]);
          line(x - 4, base, x - 4, y, s.steel, 2);
          c.setLineDash([]);
          dot(x - 4, y, s.steel, 2);
        }
        const value = api.spectra[Number(hann)][f];
        const y = Y(growth * amplitudeAt(f, blend));
        line(x, base, x, y, s.blue, stroke * 1.4);
        dot(x, y, s.blue);
        if (focus && (f === 10 - pair || f === 11 + pair)) {
          const sign = f < 10.5 ? -1 : 1;
          const u = x - sign * (1 - travel) * (end - start) / (pair ? 10 : 20);
          line(u, base, u, y, s.orange, 2);
          dot(u, y, s.orange, 4);
          const tag = X(10.5 + sign * (3.15 + 0.15 * travel));
          const v = Y(0.65 - 0.18 * pair + 0.07 * (1 - travel));
          c.setLineDash([stroke * 2, stroke * 2]);
          line(u, y, tag, v, s.edge);
          c.setLineDash([]);
          d.plate(s, value.toFixed(2), tag, v, {color: 'orange'});
        }
      }
    },
  });
})();

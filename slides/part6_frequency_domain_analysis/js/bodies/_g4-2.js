// composition: Shared plotting primitives for timed records and frequency guides.
window.G42 = (() => {
  const d = DspKit;
  function frame(s, count = 1, reserve = 0) {
    const l = s.label;
    const gap = l * 0.5;
    const stack = s.w < count * l * 8;
    const w = (s.w - gap) / (stack ? 1 : count) - gap;
    const h = (s.h - gap - 2 * reserve) / (stack ? count : 1) - gap;
    return Array.from({length: count}, (_, i) => {
      const box = {x: gap + (stack ? 0 : i * (w + gap)), y: reserve + gap + (stack ? i * (h + gap) : 0), w, h};
      d.card(s, box);
      return box;
    });
  }

  function plot(s, b, top, ticks, max, titles = true) {
    const l = s.label;
    const box = {x: b.x + l * 0.35, y: b.y + top, w: b.w - l * 0.7, h: b.h - top - l * 0.25};
    const x = [ticks[0], ticks.at(-1), ticks, titles ? 'Frequency (Hz)' : ''];
    const y = [0, max, [0, max], titles ? 'Amplitude (units)' : ''];
    return d.axes(s, box, {x, y});
  }

  function points(samples, fs, lo, hi, pad) {
    const {freqs, values} = d.amplitude(samples, fs, {pad});
    return Array.from(freqs, (x, i) => ({x, y: values[i]})).filter(p => p.x >= lo && p.x <= hi);
  }

  function dot(s, x, y, color, radius = 0.14) {
    const c = s.ctx;
    c.fillStyle = s[color];
    c.beginPath();
    c.arc(x, y, radius * s.label, 0, 2 * Math.PI);
    c.fill();
  }

  function line(s, x, y, x2, y2, color, dashed = false) {
    const c = s.ctx;
    c.strokeStyle = s[color];
    c.lineWidth = s.label * (dashed ? 0.055 : 0.11);
    c.setLineDash(dashed ? d.DASH : []);
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(x2, y2);
    c.stroke();
    c.setLineDash([]);
  }

  function sweep(s, chart, data, p, color = 'blue') {
    const {X, Y} = chart;
    const x = chart.x0 + (chart.x1 - chart.x0) * p;
    for (const a of data) {
      if (a.x <= x) dot(s, X(a.x), Y(a.y), color);
    }
    if (p < 1) line(s, X(x), Y(0), X(x), Y(chart.y1), 'orange', true);
  }

  function strip(s, b, samples, p, color = 'blue', height = 2) {
    const l = s.label;
    const left = b.x + l * 0.6;
    const w = b.w - l * 1.2;
    const y = b.y + l * (0.45 + height / 2);
    const scale = l * height * 0.46 / Math.max(...samples.map(Math.abs));
    const X = i => left + w * i / samples.length;
    const Y = v => y - v * scale;
    const chart = {X, Y, plot: {x: left, y: y - l * height / 2, w, h: l * height}, x0: 0, x1: samples.length};
    line(s, left, y, left + w, y, 'edge');
    d.trace(s, chart, samples, samples.length, {color, alpha: 0.24, tip: false});
    d.trace(s, chart, samples, p * samples.length, {color});
    return chart;
  }

  function choice(id, label, options, draw) {
    Scene.register(id, {
      controls: [{type: 'choice', label, options, value: options[0]}],
      step(stage, api) {
        api.setValue(label, options[stage === 1 ? 0 : 1]);
        api.changed = null;
      },
      change(api) {
        api.changed = api.since;
      },
      draw(api, t) {
        const index = options.indexOf(api.values[label]);
        draw(api.surface, t, api.since - (api.changed ?? 0), index, api.stage, api.changed !== null);
      },
    });
  }

  function noise(seconds) {
    const j = d.Records.J;
    const samples = j.samples(seconds);
    const tone = d.sample(d.tone(25, 0.2), j.fs, seconds);
    const bins = points(samples, j.fs, 0, 100);
    const others = bins.filter(v => v.x !== 25).sort((a, b) => a.y - b.y);
    const mid = Math.floor(others.length / 2);
    const median = (others[mid].y + others[others.length - 1 - mid].y) / 2;
    return {samples, tone, bins, others, median};
  }

  function noisePlot(s, b, record, t, age, duration, showMedian) {
    const l = s.label;
    const p = Math.min(1, age / duration);
    const tip = p < 1 ? p : d.loop(t, duration) / duration;
    const inset = {...b, w: b.w * (showMedian ? 1 : 0.64)};
    const stripChart = strip(s, inset, record.samples, tip, 'grey', 1.7);
    d.trace(s, stripChart, record.tone, tip * record.tone.length, {color: 'blue'});
    d.label(s, b, 'Slowed playback', b.x + l, b.y + 2.8 * l, {align: 'left'});
    const a = plot(s, b, 3.7 * l, [0, 25, 50, 75, 100], 0.22);
    const growth = d.ramp(age, duration, 0.8);
    const c = s.ctx;
    c.strokeStyle = s.grey;
    c.lineWidth = Math.max(1, l * 0.1);
    c.beginPath();
    for (const v of record.others) {
      c.moveTo(a.X(v.x), a.Y(0));
      c.lineTo(a.X(v.x), a.Y(v.y * growth));
    }
    c.stroke();
    const peak = record.bins.find(v => v.x === 25);
    d.stems(s, a, [peak], {growth});
    if (showMedian) {
      const p = d.ramp(age, duration + 0.8, 1);
      line(s, a.X(0), a.Y(record.median), a.X(100 * p), a.Y(record.median), 'deep', true);
    }
    return a;
  }

  return {noise, noisePlot, frame, plot, points, dot, line, sweep, strip, choice};
})();

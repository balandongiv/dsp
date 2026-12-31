// composition: A magnified current trace feeds three frequency spans and one ratio.
(() => {
  'use strict';
  const {d, wave, stem, line} = G61;
  const fs = 1000;
  const fundamental = 60;
  const third = 3 * fundamental;
  const current = d.mix(d.tone(fundamental), d.tone(third, 0.5));
  const spectrum = d.amplitude(d.sample(current, fs, 1), fs);
  const [basePeak, thirdPeak] = [fundamental, third].map(f => spectrum.values[spectrum.freqs.indexOf(f)]);
  const ratio = Math.round(100 * thirdPeak / basePeak);
  const window = 3 / fundamental;
  const axes = {x: [0, 200, [0, 60, 120, 180], 'Frequency (Hz)'], y: [0, 1, [0, 1]]};

  Scene.register('current-third', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const wide = s.w >= 600 && s.w >= 19 * l;
      const margin = 0.5 * l;
      const trace = {x: margin, y: margin, w: wide ? s.w * 0.46 : s.w - l, h: wide ? s.h - l : 5.3 * l};
      const plot = {
        x: wide ? trace.x + trace.w + margin : margin,
        y: wide ? margin : trace.y + trace.h + 0.18 * l,
        w: wide ? s.w - trace.w - 1.5 * l : trace.w,
        h: 0,
      };
      const footer = {...plot, y: s.h - 2.85 * l, h: 2.35 * l};
      plot.h = footer.y - plot.y - 0.1 * l;
      d.card(s, trace);
      d.card(s, plot);
      d.label(s, trace, 'Slowed playback', trace.x + trace.w / 2, trace.y + 0.75 * l);
      const y = trace.y + (trace.h + 1.75 * l) / 2;
      const left = trace.x + margin;
      const width = trace.w - l;
      line(s, [[left, y], [left + width, y]], s.grid, 0.06, d.DASH);
      wave(s, left, y, width, (trace.h - 2.25 * l) / 3, p => current(p * window), d.loop(t, 3) / 3,
        s.blue, [], 150);
      d.label(s, plot, 'Peak current (A)', plot.x + plot.w / 2, plot.y + 0.66 * l);
      const chart = d.axes(s, {...plot, y: plot.y + 1.16 * l, h: plot.h - 1.16 * l}, axes);
      for (let i = 0; i < 3; i++) {
        const progress = stage === 1 ? d.stagger(since, i, 0.68, 0.65) : 1;
        if (progress === 0) continue;
        const start = chart.X(i * fundamental);
        const end = chart.X((i + progress) * fundamental);
        const y = chart.Y(0.24);
        const tick = Math.min(l * 0.24, chart.plot.h * 0.19);
        const color = stage === 2 ? s.grid : i === 2 ? s.purple : s.blue;
        line(s, [[start, y - tick], [start, y], [end, y], [end, y - tick]], color, 0.075);
      }

      d.label(s, footer, 'Base', chart.X(fundamental), footer.y + 0.5 * l, {color: s.blue});
      d.label(s, footer, 'Third', chart.X(third), footer.y + 0.5 * l, {color: s.purple});
      if (stage === 1) return;
      const growth = d.ramp(since, 0.16, 0.9);
      const fraction = thirdPeak.toFixed(1) + ' ÷ ' + basePeak.toFixed(0) + ' = ' + ratio + ' %';
      stem(s, chart, fundamental, basePeak * growth, s.blue);
      stem(s, chart, third, thirdPeak * growth, s.purple, 2);
      if (growth === 1) {
        const result = {x: footer.x + footer.w / 2 - 4.8 * l, y: footer.y + 1.06 * l, w: 9.6 * l, h: 1.2 * l};
        d.card(s, result);
        d.label(s, result, fraction, result.x + result.w / 2, result.y + result.h / 2, {color: s.purple});
      }
    },
  });
})();

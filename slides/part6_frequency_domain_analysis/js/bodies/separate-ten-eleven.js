// composition: Three recording lengths fill peak cards, with one capture enlarged.
(() => {
  const d = DspKit;
  const g = G42;
  const {H, E} = d.Records;
  const lengths = H.durations.filter(n => n !== 1);
  const options = lengths.map(n => n + ' s');
  const records = lengths.map(n => {
    const samples = H.samples(n);
    const component = E.samples(10);
    const first = samples.map((_, i) => component[i % component.length]);
    return {
      first,
      second: samples.map((v, i) => v - first[i]),
      guide: g.points(samples, H.fs, 8, 13, H.pad),
      grid: g.points(samples, H.fs, 8, 13),
    };
  });

  function spectrum(s, b, i, {active, compact, age, time}) {
    const l = s.label;
    const r = records[i];
    d.card(s, b, {line: active ? 'mid' : 'edge'});
    d.label(s, b, options[i], b.x + b.w / 2, b.y + 0.96 * l);
    const inset = !compact && (b.h >= 9.5 * l);
    const left = b.x + (compact ? 0.62 : 2.65) * l;
    const right = b.x + b.w - 0.82 * l;
    const top = b.y + (inset ? 4.55 : 1.95) * l;
    const bottom = b.y + b.h - (compact ? 0.55 : 1.9) * l;
    const chart = {
      plot: {x: left, y: top, w: right - left, h: bottom - top},
      X: f => left + (right - left) * (f - 8) / 5,
      Y: a => bottom - (bottom - top) * a / 1.5,
    };
    for (const f of [8, 10, 11, 13]) {
      const x = chart.X(f);
      g.line(s, x, top, x, bottom, 'grid');
      if (!compact) d.label(s, b, String(f), x, bottom + 0.94 * l);
    }
    g.line(s, left, top, right, top, 'grid');
    g.line(s, left, top, left, bottom, 'steel');
    g.line(s, left, bottom, right, bottom, 'steel');
    if (!compact) {
      d.label(s, b, '1.5', left - 0.5 * l, top, {align: 'right'});
      d.label(s, b, '0', left - 0.5 * l, bottom, {align: 'right'});
    }
    if (age < 0) return;
    const pass = age < 2 ? age / 2 : d.loop(time, 2) / 2;
    if (inset) {
      const strip = g.strip(s, {...b, x: b.x + 0.4 * l, y: b.y + 1.2 * l, w: b.w - 0.8 * l}, r.first,
        active ? pass : 1, 'blue', 2.6);
      d.trace(s, strip, r.second, r.second.length, {color: 'purple', dash: d.DASH, alpha: 0.2, tip: false});
      d.trace(s, strip, r.second, (active ? pass : 1) * r.second.length, {color: 'purple', dash: d.DASH});
    }
    const growth = d.ramp(age, 0.3, 1.2);
    if (growth > 0) {
      d.curve(s, chart, r.guide.map(a => ({x: a.x, y: a.y * growth})), {color: 'blue', width: 0.13 * l});
      for (const a of r.grid) g.dot(s, chart.X(a.x), chart.Y(a.y * growth), 'deep', 0.1);
    }
    if (active && !inset) {
      if (growth < 1) {
        g.line(s, left, top, left + (right - left) * Math.min(1, age / 2), top, 'mid');
      } else {
        const index = Math.min(r.guide.length - 1, Math.floor(pass * r.guide.length));
        const a = r.guide[index];
        g.dot(s, chart.X(a.x), chart.Y(a.y), 'orange');
      }
    }
  }

  Scene.register('separate-ten-eleven', {
    controls: [{type: 'choice', label: 'Duration', options, value: options[0]}],
    step(stage, api) {
      api.setValue('Duration', options[stage >= 2 ? 1 : 0]);
      api.selection = null;
      api.explored = new Map();
    },
    change(api) {
      const index = options.indexOf(api.values.Duration);
      api.selection = index;
      api.explored ??= new Map();
      if (!api.explored.has(index)) api.explored.set(index, api.since);
    },
    draw(api, t) {
      const {surface: s, stage, since} = api;
      const l = s.label;
      const stacked = s.w < 550 || s.w < 16 * l;
      const active = api.selection ?? (stage >= 2 ? (since >= 2.75 ? 2 : 1) : 0);
      if (api.selection == null && api.values.Duration !== options[active]) {
        api.setValue('Duration', options[active]);
      }
      const full = {x: 0, y: 0, w: s.w, h: s.h};
      const margin = 0.55 * l;
      const top = 2.65 * l;
      const height = s.h - top - 2.08 * l;
      d.label(s, full, 'Amplitude (units)', margin, 1.24 * l, {align: 'left'});
      d.label(s, full, 'Slowed playback', s.w - margin, 1.24 * l, {align: 'right'});
      d.label(s, full, 'Frequency (Hz)', s.w / 2, s.h - l);
      let small = 0;
      records.forEach((_, i) => {
        const compact = i !== active;
        const usableWidth = s.w - 2 * margin;
        const mainHeight = height * 0.70;
        const mainWidth = (usableWidth - margin) * 0.68;
        let box = {x: margin, y: top, w: mainWidth, h: height};
        if (stacked) {
          const smallWidth = (usableWidth - margin) / 2;
          box = compact
            ? {x: margin + small++ * (smallWidth + margin), y: top + mainHeight + margin,
              w: smallWidth, h: height - mainHeight - margin}
            : {x: margin, y: top, w: usableWidth, h: mainHeight};
        } else if (compact) {
          const smallHeight = (height - margin) / 2;
          box = {x: 2 * margin + mainWidth, y: top + small++ * (smallHeight + margin),
            w: usableWidth - mainWidth - margin, h: smallHeight};
        }
        const age = i === 0 ? (stage >= 2 ? 10 : since) : stage >= 2 ? since - (i - 1) * 2.75 : -1;
        const picked = api.explored?.get(i);
        const visibleAge = picked === undefined ? age : Math.max(age, since - picked);
        spectrum(s, box, i, {active: i === active, compact, age: visibleAge, time: t});
      });
    },
  });
})();

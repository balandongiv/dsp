// composition: Paired motor recorders feed unequal spectra beneath equally filled power strips.
(() => {
  'use strict';
  const {d, rate, heights, power, text, line, dot, stem} = G61;
  const baseline = Math.sqrt(2 * power);
  const cosine = turns => Math.cos(2 * Math.PI * turns);
  const panels = [
    {name: 'Baseline', amplitudes: [baseline], signal: turns => baseline * cosine(turns), power: baseline ** 2 / 2},
    {
      name: 'Comparison',
      amplitudes: heights,
      signal: turns => d.Records.K.fn(turns / rate),
      power,
    },
  ];
  const fullScale = heights.reduce((sum, height) => sum + height, 0);
  const maxAmplitude = 1.2;

  function recorder(s, {x, y, w, radius: r, height}, turns, signal) {
    const block = (dx, dy, width, high, fill) => {
      d.card(s, {x: x + dx * r, y: y + dy * r, w: width * r, h: high * r},
        {fill, line: 'line', radius: 0.13});
    };
    block(0.22, 0.62, 0.5, 0.27, 'deep');
    block(1.46, 0.62, 0.5, 0.27, 'deep');
    block(0.08, 0.81, 2.21, 0.19, 'deep');
    block(0.1, -0.69, 2.21, 1.43, 'pale');
    block(0.67, -0.99, 0.79, 0.3, 'card');
    for (const offset of [-0.43, -0.21, 0, 0.21, 0.43]) {
      line(s, [[x + 0.26 * r, y + offset * r], [x + 1.48 * r, y + offset * r]], s.line, 0.07);
    }

    const cx = x + 2.11 * r;
    const coupling = 0.83 * r;
    d.shaft(s, {x: cx - coupling, y: y - coupling, w: 2 * coupling, h: 2 * coupling},
      Math.PI + 2 * Math.PI * turns);
    const left = x + 3.65 * r;
    const right = x + w;
    const points = Array.from({length: 101}, (_, i) => {
      const p = i / 100;
      return [left + (right - left) * p, y + height * signal(turns - p)];
    });
    line(s, [[left, y], [right, y]], s.grid, 0.06);
    line(s, points, s.blue, 0.14);

    const angle = Math.PI / 2 + 2 * Math.PI * turns;
    const keyX = cx + 0.29 * r * Math.cos(angle);
    const keyY = y + 0.29 * r * Math.sin(angle);
    line(s, [[keyX, keyY], [x + 3.1 * r, keyY], points[0]], s.steel, 0.07, d.DASH);
    dot(s, ...points[0], s.blue, 0.19);
  }

  Scene.register('equal-level-motor', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const w = (s.w - 1.6 * l) / 2;
      const graphBottom = s.h - 3.02 * l;
      const graphTop = s.h * 0.47;
      const wheelY = (1.65 * l + graphTop - 2.22 * l) / 2;
      const swing = Math.max(0.7 * l, wheelY - 1.57 * l);
      const colors = [s.blue, s.orange, s.purple];
      text(s, 'Slowed playback', s.w / 2, l);
      panels.slice(0, stage).forEach((panel, i) => {
        const x = 0.55 * l + i * (w + 0.5 * l);
        const radius = Math.min(1.25 * l, w * 0.115, swing);
        recorder(s, {x: x + 0.15 * l, y: wheelY, w: w - 0.25 * l, radius, height: 0.72 * swing},
          t, turns => panel.signal(turns) / fullScale);
        const nameY = graphTop - 1.73 * l;
        const powerY = graphTop - 0.56 * l;
        const gain = i + 1 === stage ? d.ramp(since, 0.8, 1) : 1;
        const bar = {x: x + 0.48 * l, y: powerY - 0.13 * l, w: w - 7.04 * l, h: 0.26 * l};
        d.card(s, bar, {fill: 'pale', line: 'edge'});
        text(s, panel.name, x + w / 2, nameY);
        if (gain === 1) {
          d.card(s, {...bar, w: bar.w * panel.power}, {fill: 'mid', line: 'mid'});
          d.label(s, {x, y: powerY - l, w, h: 2 * l}, panel.power.toFixed(3) + ' units²',
            x + w - 0.35 * l, powerY, {color: s.blue, align: 'right'});
        }

        const box = {x, y: graphTop, w, h: s.h - graphTop - 0.37 * l};
        d.card(s, box);
        text(s, 'Amplitude (units)', x + w / 2, graphTop + 0.79 * l);
        const left = x + 2.35 * l;
        const right = x + w - 0.82 * l;
        const top = graphTop + 1.77 * l;
        const X = f => left + (right - left) * f / 80;
        const Y = a => graphBottom - (graphBottom - top) * a / maxAmplitude;
        line(s, [[left, top], [right, top]], s.grid, 0.07, d.DASH);
        line(s, [[left, top], [left, graphBottom], [right, graphBottom]], s.steel, 0.07);
        text(s, maxAmplitude, left - 1.08 * l, top);
        text(s, 0, left - 1.08 * l, graphBottom);
        for (const f of [0, rate, 2 * rate, 3 * rate]) text(s, f, X(f), graphBottom + 0.94 * l);
        text(s, 'Frequency (Hz)', x + w / 2, s.h - 0.91 * l);
        panel.amplitudes.forEach((a, k) => stem(s, {X, Y}, rate * (k + 1), a * gain, colors[k], k));
      });
    },
  });
})();

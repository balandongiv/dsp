// composition: A driven overhead spring swings farther as the response marker climbs toward its mode.
(() => {
  'use strict';
  const {d, rate, line, dot, text} = G61;
  const response = offset => 1 / (1 + 14 * offset * offset);
  const from = -1;
  const between = -0.26;
  const approachSeconds = 2;
  const matchSeconds = 0.8;

  function spring(s, x, top, bottom, l) {
    const lead = 0.23 * l;
    const coil = Array.from({length: 19}, (_, i) => [
      x + (i % 2 ? 0.48 : -0.48) * l,
      top + lead + (bottom - top - 2 * lead) * i / 18,
    ]);
    line(s, [[x, top], ...coil, [x, bottom]], s.line, 0.115);
  }

  function oscillator(s, x, top, middle, phase, offset, l) {
    const cap = top + Math.cos(phase) * 0.16 * l;
    const lag = Math.atan2(1, -3.8 * offset);
    const excursion = 1.05 * l * response(offset);
    const displacement = excursion * Math.cos(phase - lag);
    const center = middle + displacement;
    const beam = {x: x - 2 * l, y: top - 0.95 * l, w: 4 * l, h: 0.36 * l};
    d.card(s, beam, {fill: 'deep', line: 'line', radius: 0.12});
    for (const sign of [-1, 1]) {
      const rail = x + sign * 1.63 * l;
      line(s, [[rail, top - 0.59 * l], [rail, top + 0.56 * l]], s.line, 0.1);
      dot(s, rail, cap, s.deep, 0.13);
    }
    d.card(s, {x: x - 1.65 * l, y: cap - 0.17 * l, w: 3.3 * l, h: 0.34 * l},
      {fill: 'mid', line: 'line', radius: 0.1});
    spring(s, x, cap + 0.17 * l, center - 0.52 * l, l);

    for (const sign of [-1, 1]) {
      line(s, [[x + 1.68 * l, middle + sign * excursion], [x + 2.13 * l, middle + sign * excursion]],
        s.steel, 0.065, d.DASH);
    }
    const mass = {x: x - 1.46 * l, y: center - 0.52 * l, w: 2.92 * l, h: 1.04 * l};
    d.card(s, mass, {fill: 'pale', line: 'line', radius: 0.19});
    line(s, [[x - 1.18 * l, center + 0.24 * l], [x + 1.18 * l, center + 0.24 * l]], s.line, 0.06);
    dot(s, x - 0.94 * l, center, s.deep, 0.12);
    dot(s, x + 0.94 * l, center, s.deep, 0.12);
    return [x + 2.13 * l, middle - excursion];
  }

  Scene.register('define-resonance', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const left = s.w * 0.34;
      const right = s.w - 0.78 * l;
      const x = (left + right) / 2;
      const base = s.h - 4.48 * l;
      const top = 2.98 * l;
      const X = offset => x + (right - left) * offset / 2;
      const Y = offset => base - (base - top) * response(offset);
      const duration = stage === 1 ? approachSeconds : matchSeconds;
      const source = stage === 1 ? from : between;
      const target = stage === 1 ? between : 0;
      const age = Math.min(since, duration);
      const offset = source + (target - source) * age / duration;
      const turns = (t - since) * 0.85 + (0.95 + 0.25 * source) * since
        + 0.25 * (target - source) * (age * age / (2 * duration) + since - age);
      const aligned = stage === 2 && since >= matchSeconds;
      const machine = oscillator(s, s.w * 0.155, 3.25 * l, (top + base) / 2 + 0.61 * l,
        2 * Math.PI * turns, offset, l);

      text(s, 'Schematic', s.w / 2, l);
      text(s, 'Response', (left + x) / 2, 2.13 * l);
      line(s, [[left, base], [right, base]], s.steel, 0.08);
      line(s, [[x, Y(0)], [x, base]], s.blue, 0.075, d.DASH);
      const path = Array.from({length: 161}, (_, i) => [X(i / 80 - 1), Y(i / 80 - 1)]);
      line(s, path, s.edge, 0.12);
      const marked = [X(offset), Y(offset)];
      line(s, [...path.slice(0, Math.floor((offset + 1) * 80) + 1), marked], s.blue, 0.15);
      if (aligned) line(s, path.slice(69, 92), s.orange, 0.16);
      line(s, [machine, [left - 0.6 * l, marked[1]], marked], s.steel, 0.06, d.DASH);
      line(s, [marked, [marked[0], base]], s.orange, 0.085, d.DASH);
      dot(s, ...marked, s.orange, 0.19);

      const bottom = {x: 0, y: base, w: s.w, h: s.h - base};
      d.label(s, bottom, 'Forcing rate', marked[0], base + 1.01 * l, {color: s.orange});
      const modeY = base + 2.22 * l;
      d.label(s, bottom, rate + ' Hz', x, modeY, {color: s.blue});
      d.label(s, bottom, 'Natural rate', x + 2 * l, modeY, {align: 'left'});
      if (aligned) {
        const y = s.h - 0.98 * l;
        d.plate(s, rate + ' Hz', s.w / 2 - 4.95 * l, y, {color: 'orange'});
        text(s, '÷', s.w / 2 - 2.19 * l, y);
        d.plate(s, rate + ' Hz', s.w / 2 + 0.56 * l, y, {color: 'blue'});
        text(s, '= ' + rate / rate, s.w / 2 + 3.48 * l, y);
      }
    },
  });
})();

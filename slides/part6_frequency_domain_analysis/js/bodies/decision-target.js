// composition: A side-on motor recorder branches into a shaft pointer and overlaid spectra.
(() => {
  'use strict';
  const {d, line, dot} = G61;
  function motor(s, x, y, u, turns, position, load) {
    const part = (dx, dy, w, h, fill) => {
      d.card(s, {x: x + dx * u, y: y + dy * u, w: w * u, h: h * u},
        {fill, line: 'line', radius: 0.12});
    };
    part(0.18, 0.48, 0.52, 0.37, 'deep');
    part(1.77, 0.48, 0.5, 0.37, 'deep');
    part(0.03, 0.8, 2.48, 0.14, 'deep');
    part(0.08, -0.56, 2.39, 1.16, 'pale');
    part(2.32, -0.11, 0.92, 0.22, 'deep');
    part(2.09, -0.58, 0.37, 1.18, 'card');
    for (const offset of [-0.4, -0.21, 0, 0.21, 0.4]) {
      line(s, [[x + 0.25 * u, y + offset * u], [x + 1.97 * u, y + offset * u]], s.line, 0.055);
    }
    const cx = x + 3.09 * u;
    const radius = 0.54 * u;
    const angle = Math.PI / 2 + 2 * Math.PI * turns;
    d.shaft(s, {x: cx - radius, y: y - radius, w: 2 * radius, h: 2 * radius}, angle);
    part(3.63, -0.29 - 0.12 * load, 0.36, 0.58 + 0.24 * load, 'pale');
    const sx = x + (0.52 + 1.06 * position) * u;
    part((sx - x) / u - 0.17, -0.79, 0.34, 0.28, 'mid');
    dot(s, sx, y - 0.64 * u, s.card, 0.065);
    return [sx, y - 0.79 * u];
  }

  function recording(s, x, y, w, amplitude, signal, color, dash) {
    const path = Array.from({length: 101}, (_, i) => [x + w * i / 100, y - amplitude * signal(i / 50)]);
    line(s, [[x, y], [x + w, y]], s.grid, 0.055);
    line(s, path, color, 0.14, dash);
    dot(s, ...path[0], color, 0.16);
    return path[0];
  }

  Scene.register('decision-target', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const margin = 0.5 * l;
      const gap = margin;
      const full = {x: margin, y: margin, w: s.w - l, h: s.h - l};
      const source = {...full, h: full.h * 0.48};
      d.card(s, source);
      d.label(s, source, 'Schematic', s.w / 2, source.y + 0.61 * l);
      const u = Math.min(source.w * 0.113, source.h * 0.34);
      const y = source.y + source.h * 0.58;
      const x = source.x + 0.65 * l;
      const turns = t / 2;
      const sensor = motor(s, x, y, u, turns, 0, 0);
      const left = x + 4.3 * u;
      const right = s.w - 1.1 * l;
      const width = right - left;
      const waveY = source.y + source.h * 0.56;
      const gain = stage === 2 ? d.ramp(since, 0, 1.15) : 0;
      const signal = (back, harmonic) => {
        const phase = 2 * Math.PI * (turns - back / 2);
        return Math.cos(phase) + harmonic * Math.cos(2 * phase);
      };
      const tip = recording(s, left, waveY, width, source.h * 0.2, back => signal(back, 0.2), s.blue, []);
      if (gain > 0) {
        const start = left + width * (1 - gain);
        recording(s, start, waveY, width * gain, source.h * 0.2,
          back => signal(2 * (1 - gain) + back * gain, 0.5), s.purple, d.DASH);
      }
      const channel = y - 0.92 * u;
      const elbow = left - 0.17 * u;
      line(s, [sensor, [sensor[0], channel], [elbow, channel], [elbow, tip[1]], tip], s.steel, 0.06, d.DASH);

      const top = source.y + source.h + 1.08 * l;
      const h = s.h - top - margin;
      const w = (full.w - gap) / 2;
      const speed = {x: full.x, y: top, w, h};
      const condition = {...speed, x: speed.x + w + gap};
      const origin = (left + right) / 2;
      const branch = top - 0.52 * l;
      const ports = [speed.x + w / 2, condition.x + w / 2];
      ports.forEach((port, i) => {
        const color = i && stage === 2 ? s.purple : i ? s.grid : s.steel;
        line(s, [[origin, source.y + source.h], [origin, branch], [port, branch], [port, top]],
          color, 0.07, i ? d.DASH : []);
      });
      d.card(s, speed);
      d.card(s, condition);
      d.label(s, speed, 'Speed question', ports[0], top + 0.72 * l);
      d.label(s, condition, 'Condition question', ports[1], top + 0.72 * l);

      const bottom = s.h - 1.02 * l;
      const height = bottom - top - 1.57 * l;
      const speedGrowth = stage === 1 ? d.ramp(since, 0.5, 0.8) : 1;
      const pointer = stage === 1 ? d.ramp(since, 1.3, 0.72) : 1;
      const x0 = speed.x + w / 2;
      const stemY = bottom - height * speedGrowth;
      for (const box of [speed, condition]) {
        line(s, [[box.x + 0.55 * l, bottom], [box.x + w - 0.55 * l, bottom]], s.steel, 0.07);
      }
      line(s, [[x0, bottom], [x0, stemY]], s.blue, 0.16);
      dot(s, x0, stemY, s.blue, 0.18);
      if (speedGrowth === 1) {
        const arrow = stemY + (bottom - stemY) * pointer;
        line(s, [[x0 - 0.83 * l, arrow - 0.23 * l], [x0 - 0.48 * l, arrow],
          [x0 - 0.83 * l, arrow + 0.23 * l]], s.mid, 0.15);
      }

      if (stage === 1) return;
      const merge = d.ramp(since, 1, 1.25);
      const appear = d.ramp(since, 0.45, 0.55);
      [0, 1].forEach(i => {
        const color = i ? s.purple : s.blue;
        const dash = i ? d.DASH : [];
        const shift = (i === 0 ? -1 : 1) * w * 0.13 * (1 - merge);
        [0.34, 0.66].forEach((bin, k) => {
          const x = condition.x + w * bin + shift;
          const peak = k === 0 ? 1 : i ? 0.5 : 0.2;
          const y = bottom - height * (i ? appear : 1) * peak;
          line(s, [[x, bottom], [x, y]], color, i ? 0.13 : 0.2, dash);
          dot(s, x, y, color, i ? 0.13 : 0.2);
        });
      });
    },
  });
})();

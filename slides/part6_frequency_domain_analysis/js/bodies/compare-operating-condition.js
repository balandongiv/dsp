// composition: Side-on motors write two records above an operating checklist.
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

  function notes(s, box, checks) {
    const l = s.label;
    d.card(s, box);
    d.label(s, box, 'Operating notes', box.x + box.w / 2, box.y + 0.59 * l);
    const names = ['Speed', 'Load', 'Sensor position'];
    const widths = names.map(name => s.ctx.measureText(name).width + 1.42 * l);
    const total = widths.reduce((a, b) => a + b, 0);
    let x = box.x + (box.w - total) / 2;
    const y = box.y + 1.99 * l;
    names.forEach((name, i) => {
      d.card(s, {x, y: y - 0.32 * l, w: 0.63 * l, h: 0.63 * l},
        {line: 'line', radius: 0.06});
      if (checks[i]) {
        line(s, [[x + 0.12 * l, y], [x + 0.27 * l, y + 0.15 * l], [x + 0.51 * l, y - 0.17 * l]], s.blue);
      }
      d.label(s, box, name, x + 0.86 * l, y, {align: 'left'});
      x += widths[i];
    });
  }

  Scene.register('compare-operating-condition', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const margin = 0.5 * l;
      const gap = 0.4 * l;
      const wide = s.w >= 31 * l;
      const sheet = {x: margin, y: s.h - 3.32 * l, w: s.w - l, h: 2.82 * l};
      const top = 1.75 * l;
      const height = sheet.y - top - gap;
      const panelW = wide ? (sheet.w - gap) / 2 : sheet.w;
      const panelH = wide ? height : (height - gap) / 2;
      const page = {x: margin, y: margin, w: sheet.w, h: s.h - l};
      d.label(s, page, 'Schematic', s.w / 2, 0.95 * l);
      const compareAge = age => stage === 1 ? -1 : age;
      const slowdown = age => 1 - d.ramp(compareAge(age), 0, 2);
      const loading = age => 1 - d.ramp(compareAge(age), 2, 1.4);
      const placement = age => 1 - d.ramp(compareAge(age), 3.4, 1);
      notes(s, sheet, [slowdown(since) === 0, loading(since) === 0, placement(since) === 0]);

      for (let i = 0; i < 2; i++) {
        const box = {x: margin + (wide ? i * (panelW + gap) : 0),
          y: top + (wide ? 0 : i * (panelH + gap)), w: panelW, h: panelH};
        const u = Math.min(box.w * 0.103, box.h * 0.36);
        const y = box.y + box.h * 0.54;
        const x = box.x + 0.42 * l;
        const left = x + 4.25 * u;
        const right = box.x + box.w - 0.55 * l;
        const color = i ? s.purple : s.blue;
        const dash = i ? d.DASH : [];
        const turnsAt = back => {
          const age = compareAge(since - back);
          const p = Math.max(0, Math.min(1, age / 2));
          const lost = Math.max(0, age - 2 * (p - p ** 3 + p ** 4 / 2));
          return (t - back + 0.25 * i * (t - back - lost)) / 2;
        };
        const gain = age => 0.2 + 0.2 * i * (loading(age) + placement(age));
        d.card(s, box);
        d.label(s, box, i ? 'New record' : 'Reference', box.x + box.w / 2, box.y + 0.62 * l, {color});
        const sensor = motor(s, x, y, u, turnsAt(0), i * placement(since), i * loading(since));
        const center = box.y + box.h * 0.5;
        const signal = back => {
          const phase = 2 * Math.PI * turnsAt(back);
          return Math.cos(phase) + gain(since - back) * Math.cos(2 * phase);
        };
        const tip = recording(s, left, center, right - left, box.h * 0.1, signal, color, dash);
        const channel = y - 0.94 * u;
        const elbow = left - 0.16 * u;
        line(s, [sensor, [sensor[0], channel], [elbow, channel], [elbow, tip[1]], tip], s.steel, 0.055, d.DASH);
        const base = box.y + box.h - 0.48 * l;
        const growth = stage === 1 ? d.ramp(since, 0.8, 1) : 1;
        line(s, [[left, base], [right, base]], s.steel, 0.06);
        [1, 2].forEach(k => {
          const fx = left + (right - left) * k * (1 + i * slowdown(since) / 4) / 3;
          const fy = base - box.h * 0.25 * growth * (k === 1 ? 1 : gain(since));
          line(s, [[fx, base], [fx, fy]], color, 0.16, dash);
          dot(s, fx, fy, color, 0.17);
        });
      }
    },
  });
})();

// composition: Shared graph surfaces and linked rotating shafts.
(() => {
  const d = DspKit;
  const motor = d.Records.K;
  const rate = motor.rpm / 60;
  const spectrum = d.amplitude(motor.samples, motor.fs);
  const heights = [1, 2, 3].map(k => spectrum.values[spectrum.freqs.indexOf(rate * k)]);
  const power = heights.reduce((sum, a) => sum + a * a / 2, 0);

  function line(s, points, color, weight = 0.1, dash = []) {
    const c = s.ctx;
    c.save();
    c.strokeStyle = color;
    c.lineWidth = weight * s.label;
    c.lineCap = 'round';
    c.lineJoin = 'round';
    c.setLineDash(dash);
    c.beginPath();
    points.forEach(([x, y]) => c.lineTo(x, y));
    c.stroke();
    c.restore();
  }

  function dot(s, x, y, color, radius = 0.22) {
    const c = s.ctx;
    c.beginPath();
    c.arc(x, y, radius * s.label, 0, 2 * Math.PI);
    c.fillStyle = color;
    c.fill();
  }

  function text(s, word, x, y, color = s.ink) {
    d.label(s, {x: 0, y: 0, w: s.w, h: s.h}, String(word), x, y, {color, align: 'center'});
  }

  function graph(s, box, max, top, ticks, title, unit, signed = false) {
    const l = s.label;
    const left = box.x + 2.6 * l;
    const right = box.x + box.w - 1.15 * l;
    const bottom = box.y + box.h - 2.85 * l;
    const high = box.y + 2.2 * l;
    const X = f => left + (right - left) * f / max;
    const Y = a => bottom - (bottom - high) * (a / top + Number(signed)) / (signed ? 2 : 1);
    d.card(s, box);
    text(s, unit, box.x + box.w / 2, box.y + 0.9 * l);
    [0, top, ...(signed ? [-top] : [])].forEach(a => {
      line(s, [[left, Y(a)], [right, Y(a)]], a ? s.grid : s.steel, 0.06, a ? d.DASH : []);
      text(s, a, left - 1.2 * l, Y(a));
    });
    line(s, [[left, high], [left, bottom]], s.steel, 0.07);
    ticks.forEach(f => text(s, f, X(f), bottom + 0.92 * l));
    text(s, title, box.x + box.w / 2, bottom + 2.12 * l);
    return {X, Y};
  }

  function stem(s, g, f, a, color, order = 0) {
    const x = g.X(f);
    const y = g.Y(a);
    line(s, [[x, g.Y(0)], [x, y]], color, 0.18, order === 1 ? d.DASH : order === 2 ? d.DOT_DASH : []);
    dot(s, x, y, color);
  }

  function wave(s, x, y, w, h, fn, phase, color, dash = [], count = 240) {
    const points = Array.from({length: count + 1}, (_, i) => [x + w * i / count, y - h * fn(i / count)]);
    line(s, points, s.edge, 0.1);
    const visible = points.slice(0, Math.floor(phase * count) + 1);
    const tip = [x + w * phase, y - h * fn(phase)];
    line(s, [...visible, tip], color, 0.14, dash);
    dot(s, ...tip, color);
    return tip;
  }

  function wheel(s, x, y, r, phase, fn, width) {
    const angle = 2 * Math.PI * phase;
    const tip = wave(s, x + r * 1.3, y, width, r * 0.72, fn, phase, s.blue);
    line(s, [[x + r * Math.sin(angle), y - r * Math.cos(angle)], tip], s.steel, 0.05, d.DASH);
    d.shaft(s, {x: x - r, y: y - r, w: 2 * r, h: 2 * r}, angle - Math.PI / 2);
  }

  function band(s, g, f, width, color) {
    const x = g.X(f);
    const y = g.Y(0);
    const top = g.Y(1);
    line(s, [[x - width, y], [x - width, top], [x + width, top], [x + width, y]], color, 0.09, d.DASH);
  }

  function move(s, word, x, y, toX, toY, p, color) {
    d.plate(s, word, x + (toX - x) * p, y + (toY - y) * p, {color});
  }

  function machine(s, x, y, r, turns, sensor, load) {
    const c = s.ctx;
    const box = (x, y, w, h, fill) => d.card(s, {x, y, w, h}, {fill, line: 'line', radius: 0.18});
    box(x - r * 1.5, y + 0.83 * r, 3 * r, 0.25 * r, 'deep');
    box(x - 1.4 * r, y - 0.85 * r, 2.8 * r, 1.68 * r, 'pale');
    for (let i = -3; i <= 3; i++) {
      const v = y + i * r * 0.2;
      line(s, [[x - 1.25 * r, v], [x + 1.25 * r, v]], s.line, 0.055);
    }
    box(x - 0.55 * r, y - 1.15 * r, 1.1 * r, 0.35 * r, 'card');
    d.shaft(s, {x: x - r * 0.85, y: y - r * 0.85, w: 1.7 * r, h: 1.7 * r}, 2 * Math.PI * turns);
    const sx = x + sensor * r;
    box(sx - 0.24 * r, y - 1.02 * r, 0.48 * r, 0.43 * r, 'mid');
    dot(s, sx, y - 0.8 * r, s.card, 0.1);
    const rope = x + 1.8 * r;
    line(s, [[x + r, y], [rope, y], [rope, y + 0.6 * r]], s.deep, 0.08);
    box(rope - 0.35 * r, y + 0.6 * r, 0.7 * r, 0.4 * r * load, 'pale');
    c.fillStyle = s.deep;
    c.fillRect(rope - 0.24 * r, y + 0.7 * r, 0.48 * r, 0.16 * r * load);
    return [sx, y - 1.02 * r];
  }

  function rolling(s, x, y, w, h, turns, speed, gain, color, dash = []) {
    const path = Array.from({length: 201}, (_, i) => {
      const phase = (turns - speed * (1 - i / 200) * 2) * 2 * Math.PI;
      return [x + w * i / 200, y - h * (Math.cos(phase) + gain * Math.cos(2 * phase)) / 1.6];
    });
    line(s, [[x, y], [x + w, y]], s.grid, 0.06);
    line(s, path, color, 0.14, dash);
    dot(s, ...path[200], color);
    return path[200];
  }

  window.G61 = {d, rate, heights, power, line, dot, text, graph, stem, wave, wheel, band, move, machine, rolling};
})();

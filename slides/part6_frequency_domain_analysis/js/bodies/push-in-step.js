// composition: Side-by-side playgrounds compare swing arcs above scrolling push cues.
(() => {
  'use strict';
  const d = DspKit;
  const pi = Math.PI;

  function playground(s, index, time, compare) {
    const {ctx: c, label: l, w} = s;
    const stack = w < 21 * l;
    const h = stack ? s.h / 2 : s.h;
    const width = stack ? w : w / 2;
    const unit = Math.min(width / 100, (h - 2.2 * l) / 100);
    const color = index ? s.orange : s.mid;
    const left = stack ? 0 : index * width;
    const top = stack ? index * h : 0;
    d.card(s, {x: left + .16 * l, y: top + .16 * l, w: width - .32 * l, h: h - .32 * l});
    const title = index ? 'Out-of-step pushes' : 'In-step pushes';
    d.plate(s, title, left + width / 2, top + l * 1.05, {color: index ? 'orange' : 'blue'});
    const period = index && compare ? 1 : 2;
    const count = compare ? 8 / period + 1 : 1;
    const now = d.loop(time, compare ? 12 : 4) - .5;
    let angle = 0;
    let reach = 0;
    for (let i = 0; i < count; i++) {
      const age = now - i * period;
      reach = Math.max(reach, 1 - d.ease(Math.abs(age) / .43));
      if (age > 0) angle += .113 * Math.sin(pi * age) * Math.exp(-.063 * age);
    }
    angle *= 1 - d.ramp(now, compare ? 9.15 : 2.1, compare ? 2.35 : 1.4);
    const drawingTop = top + (h + 1.6 * l - 100 * unit) / 2;
    if (index === 0) d.plate(s, 'Swing', left + .23 * width, drawingTop + 16 * unit);
    c.save();
    c.translate(left + width / 2 - 50 * unit, drawingTop);
    c.scale(unit, unit);
    c.lineCap = 'round';
    function stroke(col, size, ...points) {
      c.beginPath();
      for (const [x, y] of points) c.lineTo(x, y);
      c.strokeStyle = col;
      c.lineWidth = Math.max(size, .065 * l / unit);
      c.stroke();
    }
    function oval(x, y, a, b, col) {
      c.beginPath();
      c.ellipse(x, y, a, b, 0, 0, 2 * pi);
      c.fillStyle = col;
      c.fill();
    }
    const x = 60 + 62 * Math.sin(angle);
    const y = 8 + 62 * Math.cos(angle);
    stroke(s.edge, 1, [6, 84], [94, 84]);
    oval(x, 83, 10, 1.3, s.edge);
    c.setLineDash([1, 2]);
    c.beginPath();
    c.arc(60, 8, 62, pi / 2 - .48, pi / 2 + .48);
    c.strokeStyle = s.line;
    c.stroke();
    stroke(s.edge, 1, [60, 8], [60, 76]);
    c.setLineDash([]);
    stroke(s.line, 6, [42, 7], [78, 7]);
    stroke(s.pale, 4.5, [42, 7], [78, 7]);
    for (const post of [45, 75]) {
      stroke(s.line, 2.6, [post, 10], [post, 83]);
      stroke(s.pale, 1.3, [post, 10], [post, 83]);
      stroke(s.line, .8, [post, 21], [post + (post < 60 ? 8 : -8), 10]);
      stroke(s.deep, 2, [post - 3, 83], [post + 3, 83]);
    }
    for (const offset of [-6, 6]) {
      oval(60 + offset, 8, 2, 2, s.deep);
      stroke(s.deep, 1, [60 + offset, 8], [x + offset, y]);
    }
    stroke(s.deep, 4, [x - 7, y + 1], [x + 7, y + 1]);
    stroke(color, 3, [x - 8, y], [x + 8, y]);

    // The feet stay fixed while the hips shift and the upper body leans into each push.
    const hip = 18 + 4 * reach;
    const shoulder = 20 + 14 * reach;
    const sy = 48 + 6 * reach;
    stroke(s.line, 5, [hip, 64], [13, 73], [9, 81]);
    stroke(s.deep, 3, [8, 82], [13, 82]);
    stroke(s.deep, 5, [hip, 64], [27, 72], [29, 81]);
    stroke(s.deep, 3, [28, 82], [34, 82]);
    stroke(s.line, 10, [hip, 63], [shoulder, sy]);
    stroke(s.mid, 8, [hip + 1, 62], [shoulder + 1, sy]);
    const head = shoulder + 2 + reach * 3;
    oval(head, sy - 8, 5, 6, s.line);
    oval(head + 1, sy - 7, 4.4, 5, s.pale);
    oval(head, sy - 11, 5, 3, s.deep);
    oval(head + 3.5, sy - 7, .7, .7, s.deep);
    const hand = 29 + 22 * reach;
    const hy = 64 + 6 * reach;
    const dx = hand - shoulder;
    const dy = hy - sy;
    const bend = Math.sqrt(Math.max(0, 12 ** 2 / (dx * dx + dy * dy) - .25));
    const elbow = [shoulder + dx / 2 - dy * bend, sy + dy / 2 + dx * bend];
    stroke(s.line, 3.5, elbow, [hand, hy]);
    stroke(s.mid, 4.5, [shoulder, sy], elbow);
    oval(hand, hy, 2.4, 2.4, s.line);
    oval(hand, hy, 1.7, 1.7, s.pale);
    stroke(s.edge, 1, [7, 94], [93, 94]);
    stroke(s.deep, 1, [50, 91], [50, 97]);
    for (let i = 0; i < count; i++) {
      const px = 50 + (i * period - now) * 17;
      if (px < 9 || px > 91) continue;
      stroke(color, 1.6, [px - 2, 94], [px, 90], [px + 2, 94]);
    }
    c.restore();
  }

  Scene.register('push-in-step', {
    draw(api) {
      for (let i = 0; i < 2; i++) playground(api.surface, i, api.since, api.stage >= 2);
    }
  });
})();

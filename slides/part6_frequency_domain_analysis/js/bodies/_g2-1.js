// composition: Shared drawing primitives for synchronized plots and moving index cards.
window.G21 = (() => {
  const d = DspKit;
  function panel(s) {
    const l = s.label;
    const box = {x: l * .45, y: l * .45, w: s.w - .9 * l, h: s.h - .9 * l};
    d.card(s, box);
    return (word, x, y, color = s.ink) => d.label(s, box, String(word), x, y, {color});
  }
  function line(s, points, color = s.line, width = .07, dashed = false) {
    const c = s.ctx;
    c.save();
    c.strokeStyle = color;
    c.lineWidth = width * s.label;
    c.lineJoin = c.lineCap = 'round';
    if (dashed) c.setLineDash([5, 4]);
    c.beginPath();
    for (const [x, y] of points) c.lineTo(x, y);
    c.stroke();
    c.restore();
  }
  function dot(s, x, y, color = s.orange, radius = .2) {
    const c = s.ctx;
    c.fillStyle = color;
    c.beginPath();
    c.arc(x, y, s.label * radius, 0, 2 * Math.PI);
    c.fill();
  }
  function plot(s, x, w, y, scale, fn, progress, color, count = 360) {
    const points = Array.from({length: count + 1}, (_, i) => [x + w * i / count, y - scale * fn(i / count)]);
    line(s, points, s.edge, .11);
    const end = [x + w * progress, y - scale * fn(progress)];
    line(s, [...points.slice(0, 1 + Math.floor(count * progress)), end], color, .12);
    dot(s, ...end, color);
  }
  function tile(s, x, y, value, color, width = 1.6) {
    const l = s.label;
    const box = {x: x - width * l / 2, y: y - .7 * l, w: width * l, h: 1.4 * l};
    d.card(s, box, {fill: 'pale', line: 'line'});
    d.label(s, box, String(value), x, y, {color});
  }
  return {panel, line, dot, plot, tile};
})();

// composition: Shared flat drawing primitives for the opening scenes.
'use strict';

function partSixOpening(id, draw) {
  Scene.register(id, {
    draw(api, t) {
      const s = api.surface;
      if (!s) return;
      const c = s.ctx;
      const d = DspKit;
      const narrow = s.w < 1.6 * s.h;
      const w = narrow ? 700 : 1000;
      const h = 500;
      const X = x => x * s.w / w;
      const Y = y => y * s.h / h;
      const unit = Math.min(X(1), Y(1));
      const stroke = s.label * 0.07;
      const path = (points, color = s.line, width = stroke, fill = null) => {
        c.beginPath();
        for (const [x, y] of points) c.lineTo(X(x), Y(y));
        if (fill) {
          c.closePath();
          c.fillStyle = fill;
          c.fill();
        }
        c.strokeStyle = color;
        c.lineWidth = width;
        c.stroke();
      };
      const circle = (x, y, r, fill = s.card, color = s.line) => {
        c.beginPath();
        c.arc(X(x), Y(y), unit * r, 0, Math.PI * 2);
        c.fillStyle = fill;
        c.fill();
        c.strokeStyle = color;
        c.lineWidth = stroke;
        c.stroke();
      };
      const box = (x, y, width, height, fill = 'card') =>
        d.card(s, {x: X(x), y: Y(y), w: X(width), h: Y(height)}, {fill, line: 'line'});
      const plate = (text, x, y, color = 'ink') => d.plate(s, text, X(x), Y(y), {color});
      const arrow = (x, y, angle, color = s.mid) => {
        const point = a => [x - 18 * Math.cos(angle + a), y - 18 * Math.sin(angle + a)];
        path([point(-0.5), [x, y], point(0.5)], color, stroke * 2);
      };
      const wave = (x, y, width, fn, color, end = 1) => {
        const points = [];
        for (let i = 0; i < 240 * end; i++) points.push([x + width * i / 240, y + fn(i / 240)]);
        points.push([x + width * end, y + fn(end)]);
        path(points, color, stroke * 1.7);
        return points.at(-1);
      };
      c.save();
      c.lineCap = c.lineJoin = 'round';
      draw({s, c, d, t, w, narrow, X, Y, unit, stroke, path, circle, box, plate, arrow, wave,
        stage: api.stage, age: api.since});
      c.restore();
    },
  });
}

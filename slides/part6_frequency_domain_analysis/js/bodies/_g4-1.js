(() => {
  'use strict';

  const d = DspKit;
  const fs = d.Records.E.fs;

  function frame(s) {
    const {ctx, w, h, label: l} = s;
    const left = l;
    const width = w - 2 * left;
    const x = fraction => left + fraction * width;
    const y = fraction => fraction * h;
    const text = (value, a, b, color = 'ink') => d.label(s, {x: 0, y: 0, w, h}, String(value), a, b, {color});
    function line(points, color = s.line, thickness = .07, dash = []) {
      ctx.beginPath();
      points.forEach(([a, b]) => ctx.lineTo(a, b));
      ctx.strokeStyle = color;
      ctx.lineWidth = thickness * l;
      ctx.setLineDash(dash);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    function dot(a, b, radius, color) {
      ctx.beginPath();
      ctx.arc(a, b, radius, 0, 2 * Math.PI);
      ctx.fillStyle = color;
      ctx.fill();
    }

    function ruler(b, end, steps, ticks, unit = '') {
      line([[left, b], [x(end), b]], s.ink);
      for (let i = 0; i <= steps; i++) {
        const a = x(end * i / steps);
        const major = ticks.includes(i);
        line([[a, b], [a, b - l * (major ? .4 : .2)]], s.line, .045);
        if (major) text(i + unit, a, b + .72 * l);
      }
    }

    return {ctx, w, h, l, x, y, width, text, line, dot, ruler};
  }

  globalThis.G41Frame = frame;
})();


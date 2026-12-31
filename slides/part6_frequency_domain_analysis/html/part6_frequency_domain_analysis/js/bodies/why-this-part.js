// composition: A full-width trace separates into wheel-driven rows beside a transmission tower.
Scene.register('why-this-part', {
  draw({surface: s, stage, since}, t) {
    const {ctx: c, w, h, label: l} = s;
    const d = DspKit;
    const split = stage === 1 ? 0 : stage === 2 ? d.ramp(since) : 1;
    const grid = stage === 3 ? d.ramp(since) : 0;
    const r = Math.min(h * .107, w * .078);
    const end = w - l - grid * w * .19;
    const span = end - l - split * 2 * r;
    const pen = d.loop(t, 2) / 2;
    const center = h * .24;
    const wave = (u, n) => Math.sin(2 * Math.PI * n * (u - pen));
    c.save();
    c.lineJoin = c.lineCap = 'round';
    function stroke(color, width, fill) {
      if (fill) {
        c.fillStyle = fill;
        c.fill();
      }
      c.strokeStyle = color;
      c.lineWidth = width;
      c.stroke();
    }
    function circle(x, y, radius, fill, outline = s.line) {
      c.beginPath();
      c.arc(x, y, radius, 0, Math.PI * 2);
      stroke(outline, .07 * l, fill);
    }
    if (grid) {
      c.save();
      c.globalAlpha = grid;
      c.translate(w * .9, h * .86);
      const a = w * .052;
      const b = h * .63;
      c.beginPath();
      c.moveTo(-a, 0);
      c.lineTo(0, -b);
      c.lineTo(a, 0);
      c.closePath();
      stroke(s.deep, .09 * l, s.pale);
      for (let i = 1; i <= 4; i++) {
        const y = -b * i / 5;
        const x = a * (1 - i / 5);
        c.beginPath();
        c.moveTo(-x, y);
        c.lineTo(x + a / 5, y + b / 5);
        c.moveTo(x, y);
        c.lineTo(-x - a / 5, y + b / 5);
        if (i > 1) {
          c.moveTo(-a * 1.35, y);
          c.lineTo(a * 1.35, y);
          for (const sign of [-1, 1]) {
            c.moveTo(sign * a * 1.28, y);
            c.lineTo(sign * a * 1.28, y + l * .5);
          }
        }
        stroke(s.line, .07 * l);
      }
      c.restore();
    }
    for (const n of [0, 2, 5]) {
      const color = n === 0 ? s.ink : n === 2 ? s.blue : s.orange;
      const y = center + split * h * (n === 2 ? .29 : n === 5 ? .57 : 0);
      const height = r * .8;
      const value = u => y + height * (n ? wave(u, n) : wave(u, 2) + wave(u, 5));
      const length = n ? span : end - l;
      c.save();
      c.globalAlpha = n ? .18 + .82 * split : 1;
      for (const limit of [1, pen]) {
        c.beginPath();
        for (let i = 0; i <= 160; i++) {
          const u = limit * i / 160;
          c.lineTo(l + length * u, value(u));
        }
        stroke(limit === 1 ? s.edge : color, l * (limit === 1 ? .11 : .15));
      }
      circle(l + length * pen, value(pen), l * .18, color, color);
      if (n && split) {
        c.globalAlpha = split;
        const x = end - r;
        circle(x, y, r, s.pale);
        circle(x, y, r * .84, s.card);
        const angle = 2 * Math.PI * n * (1 - pen);
        c.beginPath();
        for (let i = 0; i < 6; i++) {
          const a = angle + i * Math.PI / 3;
          c.moveTo(x, y);
          c.lineTo(x + r * .84 * Math.cos(a), y + r * .84 * Math.sin(a));
        }
        stroke(s.deep, .13 * l);
        circle(x, y, r * .21, s.mid);
        const pin = x + r * .8 * Math.cos(angle);
        c.beginPath();
        c.moveTo(l + span, value(1));
        c.lineTo(pin, value(1));
        stroke(color, l * .1);
        circle(pin, value(1), l * .17, color, color);
      }
      c.restore();
    }
    c.restore();
    d.plate(s, 'Schematic', w / 2, l);
  },
});

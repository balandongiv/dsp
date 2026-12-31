// composition: A tail bearing under magnification stays beside a helicopter turning through dawn.
Scene.register('rotor-warning', {
  draw({surface: s, stage, since}, t) {
    const {ctx: c, w, h, label: l} = s;
    const d = DspKit;
    const dawn = stage === 4 ? d.ramp(since, 0, 2) : 0;
    const zoom = stage === 1 ? d.ramp(since, 0, 1.2) : 1;
    const turn = 1 - .55 * d.ramp(since, 1, 3) * dawn;
    const r = Math.min(w * .16, h * .21);
    const scale = Math.min(w / 70, h / 46);
    const bx = w * .79;
    const by = h * .36;
    const cx = w * .29;
    const cy = h * .34;
    const line = l * .07;
    c.save();
    c.lineCap = c.lineJoin = 'round';
    c.globalAlpha = (1 - dawn) * .85;
    c.fillStyle = s.deep;
    c.fillRect(0, 0, w, h);
    c.globalAlpha = 1;
    function shape(points, fill, color = s.line, width = line) {
      c.beginPath();
      for (const [x, y] of points) c.lineTo(x, y);
      if (fill) {
        c.closePath();
        c.fillStyle = fill;
        c.fill();
      }
      c.lineWidth = width;
      c.strokeStyle = color;
      c.stroke();
    }
    function disc(x, y, radius, fill, color = s.line) {
      c.beginPath();
      c.arc(x, y, radius, 0, 2 * Math.PI);
      c.fillStyle = fill;
      c.fill();
      c.strokeStyle = color;
      c.lineWidth = line;
      c.stroke();
    }
    const tx = cx + 16 * scale * turn;
    const ty = cy - 2 * scale;
    c.save();
    c.translate(cx, cy);
    c.scale(scale * turn, scale);
    const outline = line / scale;
    shape([[1, 0], [16, -2], [16, -1], [1, 3]], s.pale, s.line, outline);
    shape([[13, -2], [14, -6], [16, -6], [16, -2]], s.card, s.line, outline);
    shape([[-10, 2], [-8, -1], [-5, -3], [1, -3], [4, -1], [4, 3], [-8, 4]], s.card, s.line, outline);
    shape([[-9, 1], [-7, -1], [-5, -2], [-5, 1]], s.deep, s.line, outline);
    shape([[-4, -2], [-1, -2], [-1, 1], [-4, 1]], s.pale, s.line, outline);
    shape([[-.4, -2], [2, -1], [2, 1], [-.4, 1]], s.pale, s.line, outline);
    shape([[-8, 5], [-7, 6], [4, 6]], null, s.deep, .65);
    for (const x of [-6, 0]) shape([[x, 4], [x - 1, 6]], null, s.deep, .5);
    shape([[-3, -3], [-3, -6]], null, s.deep, .6);
    c.restore();
    const blade = 12 * scale * Math.cos(t * 1.9);
    const hub = cx - 3 * scale * turn;
    shape([[hub - blade, cy - 6 * scale], [hub + blade, cy - 6 * scale]], null, s.deep, .7 * scale);
    disc(hub, cy - 6 * scale, scale * .55, s.mid);
    for (let i = 0; i < 3; i++) {
      const a = t * 3 + i * Math.PI * 2 / 3;
      shape([[tx, ty], [tx + 3 * scale * Math.cos(a) * turn, ty + 3 * scale * Math.sin(a)]],
        null, s.deep, .56 * scale);
    }
    disc(tx, ty, scale * .75, s.mid);
    c.setLineDash([line * 3, line * 3]);
    shape([[tx, ty], [bx, by]], null, s.card);
    c.setLineDash([]);
    c.save();
    c.globalAlpha = zoom;
    const a = Math.PI * t;
    disc(bx, by, r, s.pale);
    disc(bx, by, r * .9, s.card);
    disc(bx, by, r * .55, s.mid);
    disc(bx, by, r * .36, s.card);
    disc(bx + r * .46 * Math.cos(a), by + r * .46 * Math.sin(a), r * .048, s.deep);
    for (let i = 0; i < 8; i++) {
      const orbit = a * .55 / 1.45 + i * Math.PI / 4;
      const x = bx + r * .725 * Math.cos(orbit);
      const y = by + r * .725 * Math.sin(orbit);
      disc(x, y, r * .175, s.pale);
      const roll = orbit - orbit * .725 / .175;
      disc(x + r * .09 * Math.cos(roll), y + r * .09 * Math.sin(roll), r * .022, s.deep);
    }
    c.restore();
    const start = w * .29;
    const end = w * .8;
    const y = h - 2.7 * l;
    shape([[start, y], [end, y]], null, s.line, line * 2);
    disc(start, y, l * .22, s.mid);
    disc(end, y, l * .22, s.card);
    const progress = stage === 1 ? zoom : dawn;
    disc(start + (end - start) * progress, y, l * .24, s.deep);
    const screen = y - 1.18 * l;
    if (stage >= 3) {
      shape([[start, y], [start, screen]], null, s.deep, line * 3);
      const a = l * 1.3;
      const b = l * .82;
      shape([[start - a, screen - b], [start + a, screen - b], [start + a, screen + b],
        [start - a, screen + b]], s.card, s.deep, line * 2);
    }
    if (stage >= 2) {
      const p = stage === 4 ? 1 : d.ramp(since);
      const x = stage === 2 ? bx - (bx - start) * p : start + w * .17 * (1 - p);
      const height = stage === 2 ? by + r + (screen - by - r) * p : screen;
      const a = l * .55;
      shape([[x, height - a], [x - a, height + a], [x + a, height + a]], s.soft, s.orange, line * 2);
      shape([[x, height - a * .3], [x, height + a * .2]], null, s.ink, line * 2);
      disc(x, height + a * .55, line, s.ink, s.ink);
    }
    c.restore();
    d.plate(s, 'Schematic', w / 2, l);
    d.plate(s, '27 December 2016', start, h - l);
    if (stage >= 2) d.plate(s, 'Next day', end, h - l);
  },
});

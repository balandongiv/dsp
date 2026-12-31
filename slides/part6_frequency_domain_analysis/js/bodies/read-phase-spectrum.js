// composition: Paired dials project rotating tips onto staggered sample stems.
Scene.register('read-phase-spectrum', {
  draw({surface: s, stage, since}, t) {
    const d = DspKit;
    const {w, h, label: L, ctx: c} = s;
    const {line, dot, ramp} = SpectrumDrawing(s, t, since);
    const box = {x: .4 * L, y: .4 * L, w: w - .8 * L, h: h - .8 * L};
    d.card(s, box);
    const label = (text, x, y, color = s.ink) => d.label(s, box, String(text), x, y, {color});
    const lists = [d.Records.B.samples[0], d.Records.B.samples[2]];
    const q = stage === 1 ? 0 : stage === 2 ? ramp() : 1;
    const p = d.loop(t, 2) / 2;
    const r = Math.min(1.85 * L, .085 * w);
    const dial = h * .275;
    const base = h - 4.45 * L;
    const height = Math.min(1.42 * L, base - dial - r - .55 * L);
    const x = i => w * (.44 + .16 * i);
    label('Starting angle (°)', w / 2, 1.15 * L);
    label('Same amplitude', w * .21, h - 2.35 * L);
    label('Slowed playback', w * .23, h - L);
    label('Sample index', w * .68, h - L);
    line(w * .11, base, w * .29, base, s.ink);
    if (stage > 1) {
      line(x(0) - L, base, x(3) + L, base, s.ink);
      for (let i = 0; i < 4; i++) label(i, x(i), h - 2.35 * L);
    }
    for (let j = 0; j < 2; j++) {
      const u = w * (.29 + .42 * j);
      const dash = j ? d.DASH : [];
      const offset = -j * Math.PI * q / 2;
      const angle = offset + p * 2 * Math.PI;
      c.beginPath();
      c.arc(u, dial, r, 0, 2 * Math.PI);
      c.fillStyle = s.pale;
      c.fill();
      c.strokeStyle = s.line;
      c.lineWidth = .07 * L;
      c.stroke();
      const a = u + r * Math.cos(angle);
      const b = dial - r * Math.sin(angle);
      line(u, dial, a, b, s.blue, .14, dash);
      dot(a, b, s.blue);
      const startX = u + r * Math.cos(offset);
      const startY = dial - r * Math.sin(offset);
      line(u, dial, startX, startY, s.steel, .075, dash);
      dot(startX, startY, s.steel, .12);
      const degrees = Math.round(offset * 180 / Math.PI);
      const tagX = u + (j ? 1 : -1) * (r + 1.8 * L);
      const tag = String(degrees).replace('-', '−') + '°';
      label(tag, tagX, dial, s.blue);
      const stem = w * (.16 + .08 * j);
      const tip = base - height * (stage === 1 ? ramp() : 1);
      line(stem, base, stem, tip, s.blue, .15, dash);
      dot(stem, tip, s.blue);
      if (stage === 1) continue;
      for (let i = 0; i < 4; i++) {
        const value = j ? Math.cos(i * Math.PI / 2 + offset) : lists[0][i];
        const v = x(i) + (j - .5) * .75 * L;
        const y = base - height * (q === 1 ? lists[j][i] : value);
        line(v, base, v, y, s.blue, .13, dash);
        dot(v, y, s.blue, i === Math.floor(p * 4) ? .29 : .15);
      }
    }
  },
});

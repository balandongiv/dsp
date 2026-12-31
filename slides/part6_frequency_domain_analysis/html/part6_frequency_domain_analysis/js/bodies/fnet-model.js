// composition: Four word streams cross a shared mixer above or beside persistent benchmark cards.
Scene.register('fnet-model', {
  draw({surface: s, stage, since}, t) {
    const {ctx: c, w, h, label: l} = s;
    const d = DspKit;
    const narrow = w < 28 * l;
    const width = narrow ? w : w * .61;
    const bottom = narrow ? h - 6.7 * l : h - 2.2 * l;
    const top = 2.2 * l;
    const spacing = (bottom - top) / 4;
    const row = i => top + (i + .5) * spacing;
    const left = width * .39;
    const right = width * .61;
    const size = Math.min(spacing * .72, width * .1, l * 1.65);
    const mixed = stage === 1 ? 0 : stage === 2 ? d.ramp(since) : 1;
    const colors = [s.blue, s.deep, s.teal, s.orange];
    c.save();
    c.lineCap = c.lineJoin = 'round';
    function stroke(x, y, end, height, color, weight) {
      c.beginPath();
      c.moveTo(x, y);
      c.lineTo(end, height);
      c.strokeStyle = color;
      c.lineWidth = weight;
      c.stroke();
    }
    function tile(x, y, index, output) {
      const a = size / 2;
      d.card(s, {x: x - a, y: y - a, w: size, h: size}, {line: 'line', radius: .17});
      for (let k = 0; k < 4; k++) {
        if (!output && k !== index) continue;
        const level = y + (k - 1.5) * size * .19;
        const length = size * (.33 + .1 * ((k + index) % 4));
        stroke(x - a * .65, level, x - a * .65 + length, level, colors[k], size * .085);
      }
    }
    d.card(s, {x: left, y: top, w: right - left, h: bottom - top}, {fill: 'pale', line: 'line'});
    for (let i = 0; i < 4; i++) {
      const y = row(i);
      stroke(l, y, left, y, s.edge, l * .09);
      if (stage >= 2) stroke(right, y, width - l, y, s.edge, l * .09);
      for (let j = 0; j < 4; j++) {
        const end = y + (row(j) - y) * mixed;
        stroke(left, y, right, end, s.line, l * .055);
        const p = d.loop(t, 1.6) / 1.6;
        const x = left + p * (right - left);
        const height = y + (end - y) * p;
        stroke(x, height, x + l * .14, height, colors[i], l * .15);
      }
      const drift = d.loop(t, .8) / .8;
      for (let j = 0; j < 2; j++) {
        const u = (j + drift) / 2;
        const x = l * .55 + size / 2 + (left - l * .55 - size) * u;
        tile(x, y, i, false);
        if (stage > 1) {
          c.globalAlpha = mixed;
          tile(width - x, y, i, true);
          c.globalAlpha = 1;
        }
      }
    }
    d.plate(s, 'Word inputs', width * .2, l);
    d.plate(s, 'Fourier mixing', width * .68, l);
    d.plate(s, 'Schematic', width / 2, bottom + l);
    if (stage >= 3) {
      const x = narrow ? w / 2 : (w + width) / 2;
      const y = narrow ? h - 4.35 * l : l;
      d.plate(s, 'Benchmark', x, y);
      const half = narrow ? (w - 1.6 * l) / 2 : w - width - l;
      const a = narrow ? l * .55 : width + l * .5;
      const cardHeight = narrow ? 2.85 * l : (h - 3.6 * l) / 2;
      const first = {x: a, y: y + 1.1 * l, w: half, h: cardHeight};
      const second = {...first, x: narrow ? a + half + .5 * l : a};
      if (!narrow) second.y += cardHeight + .65 * l;
      d.card(s, first, {line: 'line'});
      const center = a + half / 2;
      d.plate(s, '92–97% BERT', center, first.y + cardHeight * .33);
      const start = a + l * .65;
      const span = half - 1.3 * l;
      const bar = first.y + cardHeight * .76;
      const growth = stage === 3 ? d.ramp(since) : 1;
      stroke(start, bar, start + span, bar, s.edge, l * .23);
      stroke(start, bar, start + span * growth * .92, bar, s.mid, l * .23);
      stroke(start + span * growth * .92, bar, start + span * growth * .97, bar, s.deep, l * .23);
      if (stage >= 4) {
        d.card(s, second, {line: 'line'});
        const speed = stage === 4 ? d.ramp(since) : 1;
        const y = second.y + cardHeight * (.26 + .05 * speed);
        const x = second.x + half / 2;
        d.plate(s, '80% faster GPU', x, y, {color: 'blue'});
        d.plate(s, '512 tokens', x, y + cardHeight * .43);
      }
    }
    c.restore();
  },
});

// composition: A square of work fills beside a branching tree at two record sizes.
Scene.register('fast-growth', {
  draw(api, t) {
    const s = api.surface;
    const d = DspKit;
    const {panel, line, dot} = window.G21;
    const label = panel(s);
    const r = d.Records.C;
    const l = s.label;
    const size = api.stage === 2 && api.since >= 2 ? 1024 : 8;
    const levels = Math.log2(size);
    const cells = Math.min(32, size);
    const p = Math.min(1, (size === 1024 ? api.since - 2 : api.since) / 2);
    const span = Math.min(s.w * .42, s.h - 6 * l);
    const left = s.w * .25 - span / 2;
    const right = s.w * .75 - span / 2;
    const top = (s.h - span) / 2;
    const c = s.ctx;
    label('Simple counts', s.w / 2, 1.2 * l);
    label('Direct', s.w * .25, 2.5 * l, s.blue);
    label('FFT', s.w * .75, 2.5 * l, s.teal);
    label(r.direct(size).toLocaleString('en-US'), s.w * .25, s.h - 2.3 * l, s.blue);
    label(r.fft(size).toLocaleString('en-US'), s.w * .75, s.h - 2.3 * l, s.teal);
    label('N = ' + size.toLocaleString('en-US'), s.w / 2, s.h - l);
    const unit = span / cells;
    const scan = d.loop(t, 3.7);
    for (let j = 0; j < cells; j++) {
      const fraction = Math.min(1, Math.max(0, p * cells - j));
      c.fillStyle = s.pale;
      c.fillRect(left, top + j * unit, span, unit - 1);
      c.fillStyle = s.blue;
      c.fillRect(left, top + j * unit, span * fraction, unit - 1);
    }
    for (let i = 1; i < cells; i++) {
      const x = left + i * unit;
      line(s, [[x, top], [x, top + span]], s.card, .05);
    }
    const center = right + span / 2;
    dot(s, center, top, s.teal);
    for (let j = 1; j <= levels; j++) {
      const count = Math.min(32, 2 ** j);
      const y = top + span * j / levels;
      const start = y - span / levels;
      const q = Math.min(1, Math.max(0, p * levels - j + 1));
      if (!q) break;
      c.beginPath();
      for (let i = 0; i < count; i++) {
        const parent = right + span * (Math.floor(i / 2) + .5) * 2 / count;
        const child = right + span * (i + .5) / count;
        c.moveTo(parent, start);
        c.lineTo(parent + (child - parent) * q, start + (y - start) * q);
      }
      c.strokeStyle = s.teal;
      c.lineWidth = Math.max(1, l * .1);
      c.stroke();
    }
    const progress = Math.min(p, scan / 3.7);
    const cursor = top + span * progress;
    line(s, [[left, cursor], [left + span, cursor]], s.orange, .12);
    line(s, [[right, cursor], [right + span, cursor]], s.orange, .12);
  }
});

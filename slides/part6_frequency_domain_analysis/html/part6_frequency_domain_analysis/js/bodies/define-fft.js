// composition: Eight index cards split by parity and fan into paired output sockets.
Scene.register('define-fft', {
  draw(api, t) {
    const s = api.surface;
    const d = DspKit;
    const {panel, line, dot, tile} = window.G21;
    const label = panel(s);
    const l = s.label;
    const step = (s.w - 2 * l) / 8;
    const x = i => l + step * (i + .5);
    const source = 1.5 * l;
    const tray = s.h * .44;
    const out = s.h - 1.6 * l;
    const colors = [s.blue, s.orange];
    const age = api.stage === 1 ? api.since : 3;
    const fold = api.stage === 2 ? d.ramp(api.since, 0, .9) : 0;
    for (let j = 0; j < 2; j++) {
      const mid = x(1.5 + 4 * j);
      label(j ? 'Odd positions' : 'Even positions', mid, tray - 1.6 * l, colors[j]);
      const box = {x: x(4 * j) - step / 2, y: tray - l, w: step * 4, h: 2 * l};
      d.card(s, box, {fill: 'pale', line: 'line'});
    }
    for (let i = 0; i < 8; i++) {
      const j = i % 2;
      const dest = x(Math.floor(i / 2) + 4 * j);
      const p = d.stagger(age, i, .25, .55);
      const px = x(i) + p * (dest - x(i));
      const py = source + p * (tray - source);
      dot(s, x(i), source, s.edge);
      if (fold === 0) {
        tile(s, px, py, i, colors[j]);
      } else {
        const mid = x(1.5 + 4 * j);
        const shift = (1 - fold) * (px - mid);
        dot(s, mid + shift, py, colors[j], .23);
      }
    }
    const scan = d.loop(t, 3.7) / 3.7;
    dot(s, l + scan * (s.w - 2 * l), tray + 1.35 * l, s.mid, .16);
    if (api.stage === 1) return;
    label('Same DFT', s.w / 2, out - 1.6 * l);
    for (let i = 0; i < 8; i++) {
      const q = d.stagger(api.since - .9, i, .22, .65);
      const phase = Math.PI * i / 4;
      tile(s, x(i), out, i, s.ink);
      for (let j = 0; j < 2; j++) {
        const start = x(1.5 + 4 * j);
        const end = x(i) + (j - .5) * .6 * l;
        const py = tray + q * (out - l - tray);
        const px = start + q * (end - start);
        line(s, [[start, tray], [px, py]], colors[j], .05, j === 1);
        dot(s, px, py, colors[j]);
        if (j === 1) {
          line(s, [[px, py], [px + .45 * l * Math.cos(phase), py - .45 * l * Math.sin(phase)]], s.deep);
        }
      }
    }
    const k = d.loop(t, 2) * 4;
    dot(s, x(k - .5), out + .95 * l, s.mid, .13);
  }
});

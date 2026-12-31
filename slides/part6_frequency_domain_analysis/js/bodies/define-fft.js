// composition: Alternating cards settle into two trays above eight paired output sockets.
Scene.register('define-fft', {
  draw(api, t) {
    const s = api.surface;
    const d = DspKit;
    const {panel, line, dot, tile} = window.G21;
    const label = panel(s);
    const l = s.label;
    const step = (s.w - 2 * l) / 8;
    const x = i => l + step * (i + .5);
    const source = 1.55 * l;
    const tray = s.h * .34;
    const out = s.h - 1.6 * l;
    const colors = [s.blue, s.orange];
    const age = api.stage === 1 ? api.since : 3;
    const fold = api.stage === 2 ? d.ramp(api.since, 0, .9) : 0;
    const start = tray + 1.35 * l;
    const end = out - 3.05 * l;
    for (let j = 0; j < 2; j++) {
      const mid = x(1.5 + 4 * j);
      const box = {x: x(4 * j) - step / 2, y: tray - l, w: step * 4, h: 2 * l};
      d.card(s, box, {fill: 'pale', line: 'line'});
      const name = j ? 'Odd positions' : 'Even positions';
      if (age >= 2.3) {
        label(name, mid, tray - 1.85 * l, colors[j]);
      } else {
        label(name, mid, tray + 1.85 * l, colors[j]);
      }
    }
    for (let i = 0; i < 8; i++) {
      const j = i % 2;
      const dest = x(Math.floor(i / 2) + 4 * j);
      const p = d.stagger(age, i, .25, .55);
      const px = x(i) + p * (dest - x(i));
      const py = source + p * (tray - source);
      tile(s, px, py, i, colors[j]);
    }
    if (api.stage === 1) {
      const scan = d.loop(t, 3.7) / 3.7;
      const y = tray + (age < 2.3 ? 3.2 : 1.35) * l;
      dot(s, l + scan * (s.w - 2 * l), y, s.mid, .16);
      return;
    }
    label('Same DFT', s.w / 2, out - 1.85 * l);
    for (let j = 0; j < 2; j++) {
      const mid = x(1.5 + 4 * j);
      const half = 1.5 * step * (1 - fold);
      line(s, [[mid - half, start], [mid + half, start]], colors[j], .11);
      dot(s, mid, start, colors[j], .22);
    }
    for (let i = 0; i < 8; i++) {
      const q = d.stagger(api.since - .9, i, .22, .65);
      const phase = Math.PI * i / 4;
      tile(s, x(i), out, i, s.ink);
      if (!q) continue;
      for (let j = 0; j < 2; j++) {
        const origin = x(1.5 + 4 * j);
        const dest = x(i) + (j - .5) * .85 * l;
        const py = start + q * (end - start);
        const px = origin + q * (dest - origin);
        line(s, [[origin, start], [px, py]], colors[j], .06, j === 1);
        dot(s, px, py, colors[j], .18);
        if (j === 1) {
          const dx = .38 * l * Math.cos(phase);
          const dy = .38 * l * Math.sin(phase);
          line(s, [[px, py], [px + dx, py - dy]], s.deep);
        }
      }
    }
    const k = d.loop(t, 2) * 4;
    dot(s, x(k - .5), out + .95 * l, s.mid, .13);
  }
});

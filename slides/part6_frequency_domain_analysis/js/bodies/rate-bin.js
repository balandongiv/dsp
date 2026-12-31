// composition: A stretched record measures three equal jumps along a numbered rail.
Scene.register('rate-bin', {
  draw({surface: s, stage, since}, t) {
    const d = DspKit;
    const {w, h, label: L} = s;
    const {line, dot, span, ramp, mix} = SpectrumDrawing(s, t, since);
    const box = {x: L * .5, y: L * .5, w: w - L, h: h - L};
    d.card(s, box);
    const label = (text, x, y, color = s.ink) => d.label(s, box, String(text), x, y, {color});
    const duration = d.Records.A.seconds;
    const gap = 1 / duration;
    const x = i => 1.6 * L + (w - 3.2 * L) * i / 10;
    const p = stage === 1 ? ramp() : 1;
    const q = stage === 1 ? ramp(1, .85) : 1;
    const y = h * .61;
    const a = h * .13;
    const b = h * .26;
    const end = x(10 * p);
    span(x(0), end, a);
    dot(mix(x(0), end, d.loop(t, 3) / 3), a, s.blue);
    const u = w / 2 - 1.1 * L;
    label(duration + ' s', mix(w / 2, u, q), mix(h * .055, b, q));
    if (q === 1) {
      label('1 ÷', u - 2.2 * L, b);
      label('= ' + gap + ' Hz', u + 3 * L, b);
    }
    label('Bin number', w / 2, h * .375);
    label('Frequency (Hz)', w / 2, h * .93);
    line(x(0), y, x(10), y, s.ink, .1);
    for (let i = 0; i <= 10; i++) {
      line(x(i), y - L * .32, x(i), y + L * .32, s.ink);
      if (i <= 3 || i === 5 || i === 10) {
        label(i, x(i), h * .49);
        label(i * gap, x(i), h * .81);
      }
    }
    const hop = i => stage === 2 ? ramp(i * .5, .45) : 0;
    const n = hop(0) + hop(1) + hop(2);
    for (let i = 0; i < 3; i++) {
      if (hop(i)) span(x(i), x(i + hop(i)), h * .695, s.blue);
    }
    span(x(n), x(n + 1), h * .555, s.orange);
    if (n === 3) {
      dot(x(3), y, s.orange, .22 + .06 * Math.sin(t * 3));
      label('3 × ' + gap + ' Hz = ' + 3 * gap + ' Hz', w * .7, h * .695, s.blue);
    }
  },
});

(() => {
  const {scene, crossings, mix, unit} = MotionKit.b07s;
  const D = Signals.D;
  const cuts = crossings(D);
  const ms = D.length - 1;
  scene('crossing-definition', 1700, 344, 740, s => {
    const {phone, art, label, line, dot, box, time, stage, age} = s;
    const x = i => 105 + i * (phone ? 98 : 146);
    const y = v => 126 - (phone ? 31 : 27) * v;
    const beat = time * 3 % 10;
    const head = Math.min(7, beat);
    const count = cuts.filter(n => beat >= n - 1 + D[n - 1] / (D[n - 1] - D[n])).length;
    const transfer = stage > 1 ? unit(age + 0.2) : 0;
    const cx = phone ? 425 : 1430;
    const cy = phone ? 492 : 118;
    label('Acceleration m/s²', 10, 22, 40, 'left');
    label('Sample index', x(7), 22, 40, 'right');
    line(70, y(0), x(7) + 24, y(0), art.navy);
    for (const n of [-2, 0, 2]) label(n, 28, y(n));
    D.forEach((v, i) => {
      if (i) line(x(i - 1), y(D[i - 1]), x(i), y(v), art.line, 6);
      dot(x(i), y(v));
      label(i, x(i), 222);
    });
    const i = Math.min(6, Math.floor(head));
    dot(x(head), mix(y(D[i]), y(D[i + 1]), head - i), art.accent, 16);
    cuts.forEach(n => {
      const cut = n - 1 + D[n - 1] / (D[n - 1] - D[n]);
      const p = x(cut);
      const q = unit(beat - cut);
      const row = 263;
      line(p, row, p, row + 23, art.border, 9);
      if (beat < cut) return;
      dot(p, y(0), art.accent, 9);
      const top = mix(y(0), row, q);
      line(p, top, p, top + 23, art.accent, 10);
    });
    const base = 322;
    line(x(0), base, x(3.5) - 90, base);
    line(x(3.5) + 90, base, x(7), base);
    for (const k of [0, 7]) line(x(k), base - 10, x(k), base + 10);
    
    
    label('7 ms', x(3.5), 322);
    label('Crossing ticks', cx, cy - 94);
    line(cx - 125, cy + 48, cx + 125, cy + 48);
    if (stage > 1) {
      label(cuts.length, mix(phone ? 425 : 1280, cx, transfer), cy, 56);
      label('7 ms', mix(phone ? 425 : 1280, cx, transfer), cy + 105, 56);
      if (transfer === 1) label((cuts.length * 1000 / ms).toLocaleString('en-US') + ' crossings/s', cx, cy + 178, 56);
    } else {
      label(count, cx, cy, 56);
      label('7 ms', cx, cy + 105, 56);
    }
  });
})();

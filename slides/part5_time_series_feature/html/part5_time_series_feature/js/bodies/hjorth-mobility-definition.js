(() => {
  const {scene, mix, unit} = MotionKit.b07s;
  const samples = Signals.S;
  scene('hjorth-mobility-definition', 1700, 338, 760, s => {
    const {phone, time, stage, age, label, dot, line, box, art} = s;
    const x = i => 65 + i * (phone ? 175 : 228);
    const y = v => 168 - v * 20;
    const beat = time * 1.55 % 5;
    const bottom = 288;
    label('Original samples', 0, 23, 40, 'left');
    label('Successive differences', 0, 203, 40, 'left');
    line(x(0), bottom, x(4), bottom, art.border);
    samples.forEach((v, i) => {
      const px = x(i);
      if (i) {
        const prev = samples[i - 1];
        const ink = beat >= i - 1 && beat < i ? art.accent : art.mid;
        line(x(i - 1), y(prev), px, y(prev), art.mid, 7);
        line(px, y(prev), px, y(v), ink, 7);
        const p = unit(beat - i);
        const dy = mix(y(prev), bottom, p);
        if (beat >= i) {
          line(px, dy, px, dy - (v - prev) * 12, ink, 8);
          dot(px, dy - (v - prev) * 12, ink);
        }
      }
      dot(px, y(v));
    });
    const index = Math.min(3, Math.floor(beat));
    const pos = unit(beat - index);
    const px = mix(x(index), x(index + 1), pos * 1.4);
    const py = mix(y(samples[index]), y(samples[index + 1]), 3.5 * pos - 2.5);
    dot(px, py, art.accent, 15);
    if (stage < 2) return;
    const cx = phone ? 425 : 1390;
    const cy = phone ? 545 : 141;
    const p = unit(age);
    line(cx - 215, cy - 28, cx - 178, cy + 91);
    line(cx - 178, cy + 91, cx - 125, cy - 119);
    line(cx - 125, cy - 119, cx + 156, cy - 119);
    line(cx - 86, cy, cx + 86, cy);
    for (const v of [1, 4]) {
      const d = Math.sqrt(v) * 48;
      const top = cy + (v === 1 ? -84 : 24);
      const left = mix(cx + 120, cx - d / 2, p);
      box(left, top, d, d, art.paleStrong);
      label(v, left + d / 2, top + d / 2, 40);
    }
    if (p === 1) label('0.5 per sample', cx, cy + 167, 56);
  });
})();

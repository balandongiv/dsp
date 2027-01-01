(() => {
  const {scene, scores} = MotionKit.b07s;
  const rows = [Signals.A, Signals.B];
  const marks = rows.map(scores);
  scene('tkeo-signal', 1700, 415, 770, s => {
    const {art, W, phone, time, stage, label, box, line, dot} = s;
    const x = i => (phone ? 155 : 370) + i * (phone ? 92 : 180);
    const beat = time * 2 % 8;
    const angle = Math.PI * beat / 4;
    const index = Math.min(6, Math.max(1, Math.floor(beat)));
    const mid = phone ? 195 : 84;
    const gap = phone ? 345 : 172;
    const shaft = phone ? 64 : 96;
    const r = phone ? 42 : 50;
    label('Acceleration m/s²', phone ? 210 : 480, 24);
    label('Score (m/s²)²', W - 165, 24);
    rows.forEach((samples, row) => {
      const y = mid + row * gap;
      const base = y + (phone ? 135 : 88);
      const h = phone ? 17 : 7;
      if (row && stage === 1) return;
      label(row ? 'B' : 'A', phone ? shaft : 222, y - 33, 56);
      if (!row) {
        dot(shaft, y, art.paleStrong, r);
        line(shaft, y, shaft + r * Math.cos(angle), y - r * Math.sin(angle), art.navy, 8);
        dot(shaft + r * Math.cos(angle), y - r * Math.sin(angle), art.accent, 13);
      }
      line(x(0) - 25, y, x(7) + 25, y);
      const left = x(index - 1) - 35;
      const pad = phone ? 14 : 10;
      box(left, y - 4 * h - pad, x(2) - x(0) + 70, 8 * h + 2 * pad, art.pale, art.line);
      line(left, y, x(index + 1) + 35, y);
      samples.forEach((v, i) => {
        const px = x(i);
        const ink = index === i ? art.accent : art.mid;
        line(px, y, px, y - h * v, ink, 7);
        dot(px, y - h * v, ink);
        const score = marks[row][i];
        if (score === null) {
          const half = phone ? 21 : 14;
          box(px - half, base - half, 2 * half, 2 * half, art.card, art.border);
          return;
        }
        const top = base - score * (phone ? 3 : 1.7);
        line(px, base, px, top, ink, 12);
        dot(px, top, ink);
      });
      if (!phone) label('16', 225, base - 27);
      label(0, phone ? 64 : 290, base);
    });
    if (phone) {
      label('Sample index', 425, 730);
    } else {
      label('Sample index', 140, 393);
      for (let i = 0; i < 8; i++) label(i, x(i), 393);
    }
  });
})();

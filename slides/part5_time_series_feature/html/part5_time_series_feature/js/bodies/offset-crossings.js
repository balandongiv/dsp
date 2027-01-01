(() => {
  const {scene, crossings, unit, mix} = MotionKit.b07s;
  const D = Signals.D;
  scene('offset-crossings', 1030, 580, 560, s => {
    const {art, W, H, phone, label, line, box, dot, time, age, stage} = s;
    const x = i => 100 + i * (W - 365) / 7;
    const y = v => H / 2 - v * (H - 176) / 12;
    const lift = phone ? 4 : 4 * unit(time / 1.2);
    const head = time * 2.6 % 8;
    const n = Math.min(6, Math.floor(head));
    label('Acceleration m/s²', 0, 23, 40, 'left');
    label('Sample index', W - 10, 23, 40, 'right');
    for (const v of [-6, -2, 0, 2, 6]) {
      label(v, 30, y(v));
      line(75, y(v), W - 229, y(v), v ? art.border : art.navy, v ? 3 : 6);
    }
    D.forEach((v, i) => label(i, x(i), H - 25));
    if (lift > 0) {
      line(78, y(lift - 2) + 15, W - 230, y(lift - 2) + 15, art.border, 6);
    }
    for (const offset of lift ? [0, lift] : [0]) {
      const ink = offset ? art.mid : art.navy;

      D.forEach((v, i) => {
        if (i) line(x(i - 1), y(D[i - 1] + offset), x(i), y(v + offset), ink, 6);
        dot(x(i), y(v + offset), ink);
      });
      const q = Math.min(7, head);
      dot(x(q), y(offset + mix(D[n], D[n + 1], q - n)), art.accent, 15);
      const bx = W - 195;
      const mid = y(offset);
      if (stage >= 2) {
        line(bx, y(offset - 2), bx, y(offset + 2), ink);
        for (const v of [-2, 2]) line(bx - 14, y(offset + v), bx + 14, y(offset + v), ink);
        label(4, bx + 44, mid);
      }
      const name = offset ? 'D + 4' : 'D';
      if (offset === 0 && ink === art.navy || offset === 4) {
        label(name, W - 69, mid - 40);
        label(crossings(D.map(v => v + offset)).length, W - 69, mid + 28, 56);
      }
    }
  });
})();

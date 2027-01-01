(() => {
  const {scene, scores, mix, unit} = MotionKit.b07s;
  const B = Signals.B;
  const values = scores(B);
  scene('tkeo-definition', 1700, 365, 640, s => {
    const {art, W, phone, time, stage, label, box, line, dot} = s;
    const centre = W / 2;
    const gap = phone ? 280 : 510;
    const bottom = phone ? 370 : 250;
    const phase = time % 3;
    const scan = time * 2 % 3;
    const n = stage === 3 && time % 6 > 3 ? 3 : 2;
    const x = i => centre + gap * i;
    const y = v => bottom - v * (phone ? 40 : 25);
    const progress = unit(phase / 1.45);
    const left = B[n - 1];
    const right = B[n + 1];
    const value = B[n];
    const productX = phone ? centre : centre + gap;
    const productY = phone ? 470 : 98;
    const squareY = phone ? 142 : 98;
    for (const i of [-1, 0, 1]) {
      const cx = x(i);
      const v = B[n + i];
      box(cx - gap * 0.44, y(4) - 15, gap * 0.88, bottom - y(4) + 38, art.card);
      line(cx, bottom, cx, y(v), art.mid, 12);
      dot(cx, y(v), art.mid, 14);
      if (Math.floor(scan) === i + 1) dot(cx, y(v), art.accent, 17);
      if (phone) {
        label(['Left', 'Centre', 'Right'][i + 1], cx, 26);
        label(i ? 'neighbour' : 'sample', cx, 76);
      } else {
        label(['Left neighbour', 'Centre sample', 'Right neighbour'][i + 1], cx, 25);
      }
      const targetX = i ? productX + i * 75 : centre;
      const targetY = i ? productY : squareY;
      const startY = i ? (phone ? 430 : 98) : squareY;
      if (progress < 1) {
        label(v, mix(i < 0 && !phone ? centre + 115 : cx, targetX, progress), mix(startY, targetY, progress), 56);
      }
    }
    if (progress === 1) {
      label(value + '²', centre, squareY, 56);
      label(left + ' × ' + right, productX, productY, 56);
    }
    if (stage > 1 && phase > 1.45) {
      const p = unit((phase - 1.45) * 1.5);
      const end = phone ? 585 : 326;
      const sx = centre;
      label(values[n], sx, mix(phone ? 536 : 295, end, p), 58);
    }
  });
})();

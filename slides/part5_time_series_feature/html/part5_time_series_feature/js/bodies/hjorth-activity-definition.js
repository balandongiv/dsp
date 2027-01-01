(() => {
  const {scene, mix, unit} = MotionKit.b07s;
  const D = Signals.D;
  const mean = MotionKit.features(D).mean;
  const areas = D.map(v => (v - mean) ** 2);
  const activity = areas.reduce((a, b) => a + b) / D.length;
  scene('hjorth-activity-definition', 1700, 390, 690, s => {
    const {W, phone, stage, time, label, line, dot, box, art} = s;
    const x = i => (phone ? 66 : 108) + i * (phone ? 102 : 153);
    const zero = phone ? 165 : 145;
    const scale = phone ? 39 : 40;
    const tray = phone ? 360 : 320;
    const beat = time * 2.4 % 10;
    const side = phone ? 40 : 44;
    const cx = phone ? W / 2 : 1480;
    const cy = phone ? 556 : 205;
    const leveling = stage > 1 ? unit(beat - 8) : 0;
    label('Mean line', x(0), 22, 40, 'left');
    line(x(0) - 35, zero, x(7) + 40, zero);
    line(x(0) - 52, tray + 52, x(7) + 52, tray + 52, art.navy, 7);
    for (const i of [0, 7]) {
      const edge = x(i) + (i ? 52 : -52);
      line(edge, tray + 52, edge, tray + 25, art.navy, 7);
    }
    D.forEach((v, i) => {
      const tip = zero - scale * v;
      const active = Math.floor(beat) === i;
      const ink = active ? art.accent : art.mid;
      line(x(i), zero, x(i), tip, ink, 7);
      dot(x(i), tip, ink);
      const size = side * Math.sqrt(areas[i]);
      const p = unit(beat - i);
      const top = mix(Math.min(tip, zero), tray + 50 - size, p);
      const width = mix(size * p, side * Math.sqrt(activity), leveling);
      if (p > 0) {
        box(x(i) - width / 2, top + size - width, width, width, art.paleStrong, ink);
      }
    });
    if (stage > 1) {
      const sideMean = Math.sqrt(activity) * side;
      label('Activity tile', cx, cy - 110);
      box(cx - sideMean / 2, cy - sideMean / 2, sideMean, sideMean, art.accentSoft, art.accent);
      label(activity, cx, cy + 100, 56);
    }
  });
})();

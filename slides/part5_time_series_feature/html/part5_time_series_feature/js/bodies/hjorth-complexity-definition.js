(() => {
  const {scene, unit, mix} = MotionKit.b07s;
  const original = Signals.S;
  const steps = original.slice(1).map((v, i) => v - original[i]);
  scene('hjorth-complexity-definition', 1700, 350, 590, s => {
    const {W, phone, time, stage, age, label, line, dot, art} = s;
    const left = phone ? 70 : 385;
    const right = W - 70;
    const mid = (left + right) / 2;
    const y = phone ? 245 : 146;
    const top = phone ? 112 : 29;
    const bottom = phone ? 377 : 244;
    const p = unit(time / 1.4);
    const q = stage > 1 ? unit(age) : 0;
    const sweep = time * 0.5 % 1;
    const tick = left + (right - left) * sweep;
    const bracket = (x, end, height, ink) => {
      line(x, height, end, height, ink, 8);
      for (const k of [x, end]) line(k, height - 15, k, height + 15, ink, 7);
    };
    label('Signal mobility', phone ? mid : 168, phone ? 27 : top);
    label('Step mobility', phone ? mid : 168, phone ? 478 : bottom);
    line(left, y, right, y);
    for (const [i, x] of [left, mid, right].entries()) {
      line(x, y - 13, x, y + 13);
      label(['0', '0.03', '0.06'][i], x, y + 52);
    }
    bracket(left, mix(left, mid, p), top, art.mid);
    bracket(left, mix(left, right, p), bottom, art.navy);
    if (stage >= 2) {
      const pos = mix(top, bottom + (phone ? 45 : 35), q);
      bracket(left, mid - 9, pos, art.accent);
      bracket(mid + 9, right, pos, art.accent);
      if (q === 1) label(0.06 / 0.03, phone ? mid : 170, phone ? 551 : 160, 64);
    }
    const signalY = v => y - 38 - v * 5;
    const stepY = v => bottom + (phone ? -42 : 76) - v * 4;
    const plot = (values, height, ink) => {
      const dx = (right - left) / (values.length - 1);
      values.forEach((v, k) => {
        if (k) line(left + (k - 1) * dx, height(values[k - 1]), left + k * dx, height(v), ink, 5);
      });
      const pos = sweep * (values.length - 1);
      const j = Math.floor(pos);
      dot(tick, height(mix(values[j], values[j + 1], pos - j)), art.accent, 11);
    };
    plot(original, signalY, art.mid);
    plot(steps, stepY, art.navy);
  });
})();

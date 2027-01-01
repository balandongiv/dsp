(() => {
  const {scene} = MotionKit.b07s;
  scene('speed-limit', 1700, 339, 620, s => {
    const {W, H, time, stage, label, line, dot, box, art, phone} = s;
    const start = phone ? 78 : 245;
    const end = W - 90;
    const middle = H / 2;
    const x = t => start + t * (end - start);
    const y = t => middle + (phone ? 100 : 57) * Math.cos(t * Math.PI);
    const cursor = time * 0.26 % 1;
    const camera = (cx, cy, fast) => {
      const cadence = fast || stage === 2 ? 16 : 4;
      const phase = cursor * cadence;
      const flash = phase % 1 < 0.15;
      const color = flash ? art.accent : art.line;
      box(cx - 69, cy - 43, 138, 86, art.paleStrong);
      box(cx - 46, cy - 57, 40, 14, art.mid);
      dot(cx, cy, art.navy, 32);
      dot(cx, cy, color, 20);
      dot(cx + 48, cy - 24, color, 8);
      const clock = cx + 137;
      dot(clock, cy, art.paleStrong, 45);
      const theta = phase * 2 * Math.PI;
      line(clock, cy, clock + 34 * Math.sin(theta), cy - 34 * Math.cos(theta), art.navy);
      dot(clock, cy, art.navy, 7);
      if (flash) {
        line(cx - 15, cy + (fast ? 50 : -50), cx - 28, cy + (fast ? 79 : -79), color);
        line(cx + 15, cy + (fast ? 50 : -50), cx + 28, cy + (fast ? 79 : -79), color);
      }
    };
    label('Sample clock', phone ? 185 : 155, 37);
    label('Original trace', phone ? 185 : 155, H - 38);
    for (let i = 1; i <= 100; i++) {
      const a = (i - 1) / 100;
      const b = i / 100;
      line(x(a), y(a), x(b), y(b), art.mid, 7);
    }
    for (const fast of [true, false]) {
      const cadence = fast || stage === 2 ? 16 : 4;
      const ink = fast ? art.navy : art.accent;
      const last = Math.floor(cursor * cadence);
      for (let i = 0; i <= last; i++) {
        const t = i / cadence;
        if (i) {
          const prev = (i - 1) / cadence;
          const px = fast ? x(prev) : x(t);
          line(px, y(prev), px, y(t), ink, 6);
          line(x(prev), fast ? y(t) : y(prev), x(t), fast ? y(t) : y(prev), ink, 5);
        }
        dot(x(t), y(t), ink, fast ? 14 : 10);
      }
      camera(phone ? 485 : 820, fast ? 66 : H - 66, fast);
    }
  });
})();

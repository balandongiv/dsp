(() => {
  const {scene, hjorth} = MotionKit.b07s;
  const rows = [Signals.sine50, Signals.sine100, Signals.mix];
  const results = rows.map(hjorth);
  scene('hjorth-signal', 1700, 345, 760, s => {
    const {W, phone, time, stage, label, line, dot, art, ctx} = s;
    const cx = phone ? 110 : 294;
    const start = phone ? 209 : 380;
    const width = phone ? 340 : 830;
    const r = phone ? 49 : 25;
    const phase = Math.floor(time * 56);
    const end = Math.floor(phase);
    const first = phone ? 185 : 90;
    const gap = phone ? 238 : 98;
    const column = phone ? 712 : 1360;
    const right = phone ? 790 : 1575;
    label('Amplitude m/s²', phone ? 171 : 175, 24);
    label('Time ms', phone ? 490 : start + width / 2, 24);
    if (!phone) {
      label('Mobility', column, 24);
      if (stage >= 2) label('Complexity', right, 24);
    }
    rows.forEach((samples, i) => {
      const y = first + gap * i;
      const value = j => samples[((j % 10000) + 10000) % 10000];
      const angle = 2 * Math.PI * phase * (i === 1 ? 100 : 50) / 10000;
      const px = cx + r * Math.cos(angle);
      const py = y + r * Math.sin(angle);
      dot(cx, y, art.paleStrong, r);
      line(cx, y, px, py, art.navy, 6);
      dot(px, py, art.mid, 10);
      if (i === 2) {
        const fast = angle * 6;
        const dx = px + r * 0.5 * Math.cos(fast);
        const dy = py + r * 0.5 * Math.sin(fast);
        line(px, py, dx, dy, art.accent, 6);
        dot(dx, dy, art.accent, 10);
      }
      const name = ['50 Hz', '100 Hz', '50 + 300 Hz'][i];
      label(name, phone ? 15 : 0, phone ? y - 90 : y, 40, 'left');
      line(start, y, start + width, y, art.border);
      ctx.beginPath();
      for (let j = 0; j <= 400; j++) {
        const x = start + width * j / 400;
        const h = y + value(end - 400 + j) * r;
        if (!j) ctx.moveTo(x, h);
        else ctx.lineTo(x, h);
      }
      ctx.strokeStyle = art.line;
      ctx.lineWidth = 5;
      ctx.stroke();
      dot(start + width, y + value(end) * r, art.accent, 10);
      label(results[i][0].toFixed(3), column, phone ? y - 40 : y, 56);
      if (stage > 1) label(results[i][1].toFixed(2), phone ? column : right, phone ? y + 42 : y, 56);
    });
  });
})();

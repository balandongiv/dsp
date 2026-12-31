(() => {
  'use strict';
  const d = DspKit;
  const k = d.Records.K;
  const base = k.rpm / 60;
  const spectrum = d.amplitude(k.samples, k.fs);
  const tau = 2 * Math.PI;

  function motor(s, x, y, u, angle) {
    const c = s.ctx;
    c.save();
    c.translate(x, y);
    c.scale(u, u);
    function block(x, y, w, h, color) {
      c.fillStyle = color;
      c.fillRect(x, y, w, h);
    }
    function oval(x, y, a, b, color) {
      c.fillStyle = color;
      c.beginPath();
      c.ellipse(x, y, a, b, 0, 0, tau);
      c.fill();
    }
    const metal = c.createLinearGradient(0, -36, 0, 36);
    [s.steel, s.grid, s.steel, s.ink].forEach((v, i) => metal.addColorStop(i / 3, v));
    for (const foot of [21, 79]) {
      block(foot, 22, 16, 20, s.steel);
      block(foot - 6, 39, 30, 6, s.ink);
    }
    block(35, -45, 37, 16, s.steel);
    block(32, -46, 43, 5, s.ink);
    oval(20, 0, 16, 35, metal);
    block(20, -35, 75, 70, metal);
    for (let j = -4; j <= 4; j++) {
      block(25, j * 7, 68, 4, s.ink);
      block(25, j * 7, 68, 2, s.blue);
    }
    oval(95, 0, 23, 37, s.ink);
    oval(98, 0, 21, 35, metal);
    for (let j = 0; j < 6; j++) {
      oval(98 + 16 * Math.cos(j * tau / 6), 28 * Math.sin(j * tau / 6), 2, 3, s.ink);
    }
    oval(98, 0, 10, 17, s.steel);
    block(98, -10, 36, 20, metal);
    oval(131, 0, 12, 20, s.ink);
    oval(136, 0, 12, 20, s.steel);
    oval(136, 0, 7, 12, s.ink);
    oval(136 + 8 * Math.cos(angle), 14 * Math.sin(angle), 4, 4, s.paper);
    c.restore();
  }

  Scene.register('motor-multiples', {
    draw(api, t) {
      const s = api.surface;
      const {w, h, label: l, ctx: c} = s;
      const box = {x: 0, y: 0, w, h};
      const mid = h * .22;
      const u = Math.min(w / 370, (mid - .55 * l) / 46);
      const x = w * .22 - 76 * u;
      motor(s, x, mid, u, tau * t);
      d.label(s, box, 'Slowed playback', w * .23, mid * 2 + .12 * l);
      const plot = d.axes(s, {x: .6 * l, y: mid * 2 + .85 * l, w: w - 1.2 * l, h: h - mid * 2 - 1.3 * l},
        {x: [0, 80, [0, base, 2 * base, 3 * base], 'Frequency (Hz)'], y: [0, 1, [0, 1], 'Size (units)']});
      const points = [];
      for (let i = 0; i < (api.stage === 1 ? 1 : 3); i++) {
        const age = i ? api.since - (i - 1) * 1.45 : api.stage === 1 ? api.since : 3;
        if (age < 0) continue;
        const n = i + 1;
        const color = ['blue', 'orange', 'purple'][i];
        const freq = n * base;
        const size = spectrum.values[Math.round(freq * k.samples.length / k.fs)];
        const y = mid + (i - 1) * mid * .64;
        const start = w * .54;
        const wave = v => y + mid * .24 * Math.sin(tau * n * (t - v));
        c.beginPath();
        c.moveTo(x + (136 + 8 * Math.cos(tau * t)) * u, mid + 14 * u * Math.sin(tau * t));
        c.lineTo(start, wave(0));
        c.lineWidth = l * .1;
        c.strokeStyle = s[color];
        c.stroke();
        c.beginPath();
        c.arc(start, wave(0), l * .16, 0, tau);
        c.fillStyle = s[color];
        c.fill();
        c.beginPath();
        for (let j = 0; j <= 120; j++) {
          const v = Math.min(age, 1) * j / 120;
          c.lineTo(start + (w * .46 - l) * v, wave(v));
        }
        c.lineWidth = l * .15;
        c.stroke();
        points.push({x: freq, y: size, color, dash: [[], d.DASH, d.DOT_DASH][i], growth: d.ramp(age, .8, .6)});
      }
      d.stems(s, plot, points);
    }
  });
})();

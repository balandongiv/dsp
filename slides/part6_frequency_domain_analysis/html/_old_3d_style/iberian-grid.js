(() => {
  'use strict';
  const d = DspKit;
  const hz = 0.63;
  const tau = Math.PI * 2;
  Scene.register('iberian-grid', {
    draw(api, t) {
      const s = api.surface;
      const {w, h, label: l, ctx: c} = s;
      const box = {x: 0, y: 0, w, h};
      const thin = l * 0.1;
      function line(x, y, u, v, color = s.steel, width = thin) {
        c.beginPath();
        c.moveTo(x, y);
        c.lineTo(u, v);
        c.strokeStyle = color;
        c.lineWidth = width;
        c.stroke();
      }
      function disk(x, y, r, color) {
        c.beginPath();
        c.arc(x, y, r, 0, tau);
        c.fillStyle = color;
        c.fill();
      }
      d.label(s, box, 'Schematic', w * 0.2, l);
      const x = w * 0.23;
      const y = h * 0.42;
      const r = Math.min(w * 0.134, h * 0.23, y - l * 1.75);
      const metal = c.createLinearGradient(0, y - r, 0, y + r);
      [s.steel, s.paper, s.steel, s.ink].forEach((color, i) => metal.addColorStop(i / 3, color));
      line(w * 0.05, y + r, w * 0.39, y + r, s.ink, thin * 3);
      disk(x - r * 0.51, y, r, metal);
      c.fillStyle = metal;
      c.fillRect(x - r * 0.51, y - r, r * 0.51, r * 2);
      for (let i = 1; i <= 5; i++) {
        const v = y + (i - 3) * r * 0.28;
        line(x - r * 1.31, v, x, v, s.steel, thin * 1.6);
      }
      disk(x, y, r, s.steel);
      disk(x, y, r * 0.93, metal);
      disk(x, y, r * 0.82, s.ink);
      for (let i = 0; i < 12; i++) {
        const a = i * tau / 12 + t * 0.85;
        const u = k => x + r * k * Math.cos(a);
        const v = k => y + r * k * Math.sin(a);
        line(u(0.27), v(0.27), u(0.76), v(0.76), i ? s.grid : s.orange, r * 0.15);
        line(u(0.36), v(0.36), u(0.69), v(0.69), i ? s.steel : s.paper);
      }
      disk(x, y, r * 0.36, metal);
      disk(x, y, r * 0.21, s.ink);
      disk(x, y, r * 0.13, s.grid);
      const a = w * 0.47;
      const b = w * 0.79;
      const foot = h * 0.4;
      const wire = h * 0.15;
      for (const u of [a, b]) {
        for (const sign of [-1, 1]) {
          const dx = sign * w * 0.046;
          line(u, h * 0.07, u + dx, foot);
          line(u + dx, foot, u - dx * 0.55, h * 0.25);
          line(u - dx * 0.55, h * 0.25, u + dx * 0.25, wire);
          for (const v of [wire, h * 0.22]) line(u, v, u + dx * 1.2, v);
        }
      }
      for (const v of [wire, h * 0.22]) {
        line(x, y - r, a, v);
        c.beginPath();
        c.moveTo(a, v);
        c.quadraticCurveTo((a + b) / 2, v + h * 0.1, b, v);
        c.stroke();
      }
      const hub = w * 0.91;
      const blade = Math.min(w * 0.06, h * 0.11);
      line(hub, foot, hub, h * 0.21, s.steel, thin * 2);
      for (let i = 0; i < 3; i++) {
        const angle = t * 0.55 + i * tau / 3;
        line(hub, h * 0.21, hub + blade * Math.cos(angle), h * 0.21 + blade * Math.sin(angle),
          api.stage === 3 ? s.teal : s.steel, thin * 1.7);
      }
      disk(hub, h * 0.21, thin * 2, s.ink);
      const mid = h * 0.545;
      const start = w * 0.43;
      const span = w * 0.52;
      const wave = time => mid - h * 0.095 * Math.sin(tau * hz * time);
      line(a, wire, start, mid, s.grid);
      line(start, mid, start + span, mid, s.grid);
      const age = Math.min(3, t * hz);
      c.beginPath();
      for (let i = 0; i <= 240; i++) {
        c.lineTo(start + span * age * i / 720, wave(t - age * (1 - i / 240) / hz));
      }
      c.strokeStyle = s.blue;
      c.lineWidth = thin * 1.6;
      c.stroke();
      disk(start + span * age / 3, wave(t), thin * 2.6, s.orange);
      const base = h - l;
      const center = w * 0.52;
      line(w * 0.1, base, w * 0.94, base);
      for (let i = -6; i <= 6; i++) {
        const u = center + w * 0.07 * i;
        line(u, base, u, base + l * 0.3);
      }
      const gain = api.stage === 3 ? 1 : api.stage === 2 ? d.ramp(api.since, 1 / hz, 0.85) : 0;
      if (gain) {
        const v = base - gain * h * 0.17;
        line(center, base, center, v, s.blue, thin * 1.8);
        disk(center, v, thin * 2.5, s.blue);
        d.label(s, box, hz + ' Hz', center + w * 0.19, v);
      }
    },
  });
})();


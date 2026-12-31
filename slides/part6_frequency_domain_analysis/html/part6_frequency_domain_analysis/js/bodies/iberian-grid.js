(() => {
  'use strict';
  const d = DspKit;
  const hz = 0.63;
  const tau = Math.PI * 2;
  Scene.register('iberian-grid', {
    draw(api, t) {
      const s = api.surface;
      const {w, h, label: l, ctx: c} = s;
      c.lineCap = c.lineJoin = 'round';
      d.card(s, {x: l * 0.2, y: l * 0.2, w: w - l * 0.4, h: h * 0.67});
      d.card(s, {x: l * 0.2, y: h * 0.70, w: w - l * 0.4, h: h * 0.30 - l * 0.2});
      const thin = l * 0.072;
      function line(x, y, u, v, color = s.line, width = thin) {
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
      d.plate(s, 'Schematic', w * 0.2, l);
      const x = w * 0.23;
      const y = h * 0.42;
      const r = Math.min(w * 0.134, h * 0.23, y - l * 1.75);
      for (const side of [-1, 1]) {
        const u = x + side * r * 0.66;
        line(u, y + r * 0.65, u, y + r, s.deep, r * 0.21);
      }
      line(x - r, y + r, x + r, y + r, s.deep, thin * 3);
      disk(x, y, r, s.line);
      disk(x, y, r - thin, s.pale);
      for (let i = 0; i < 20; i++) {
        const angle = i * tau / 20;
        const dx = r * Math.cos(angle);
        const dy = r * Math.sin(angle);
        line(x + dx * 0.81, y + dy * 0.81, x + dx * 0.93, y + dy * 0.93);
      }
      disk(x, y, r * 0.77, s.deep);
      for (let i = 0; i < 8; i++) {
        const angle = i * tau / 8 + t * 0.85;
        const dx = r * Math.cos(angle);
        const dy = r * Math.sin(angle);
        line(x, y, x + dx * 0.63, y + dy * 0.63, i ? s.pale : s.mid, r * 0.14);
      }
      const hubSize = r * 0.87;
      d.shaft(s, {x: x - hubSize / 2, y: y - hubSize / 2, w: hubSize, h: hubSize}, t * 0.85);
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
      const active = api.stage === 3 ? d.ramp(api.since, 0, 1.4) : 0;
      const hub = w * 0.91;
      const blade = Math.min(w * 0.06, h * 0.11);
      line(hub, foot, hub, h * 0.21, s.line, thin * 2);
      for (let i = 0; i < 3; i++) {
        const angle = t * 0.55 + i * tau / 3;
        line(hub, h * 0.21, hub + blade * Math.cos(angle), h * 0.21 + blade * Math.sin(angle),
          active ? s.mid : s.edge, thin * (1.7 + active * 1.6));
      }
      disk(hub, h * 0.21, thin * 2, s.ink);
      const mid = h * 0.545;
      const start = w * 0.43;
      const span = w * 0.52;
      const wave = time => mid - h * 0.095 * Math.sin(tau * hz * time);
      c.setLineDash([thin * 3, thin * 3]);
      line(a, foot, start, mid, s.line);
      const flow = d.loop(t, 1.3) / 1.3;
      disk(a + (start - a) * flow, foot + (mid - foot) * flow, thin * 1.8, s.mid);
      c.setLineDash([]);
      line(start, mid, start + span, mid, s.grid);
      const age = Math.min(3, t * hz);
      c.beginPath();
      for (let i = 0; i <= 240; i++) {
        c.lineTo(start + span * age * i / 720, wave(t - age * (1 - i / 240) / hz));
      }
      c.strokeStyle = s.blue;
      c.lineWidth = thin * 2;
      c.stroke();
      disk(start + span * age / 3, wave(t), thin * 2.6, s.mid);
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
        d.plate(s, hz + ' Hz', center + w * 0.19, h * 0.79, {alpha: gain});
      }
    },
  });
})();

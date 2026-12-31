(() => {
  'use strict';
  const d = DspKit;
  const tau = Math.PI * 2;
  const noise = d.Records.J.samples(1);
  const peak = Math.max(...noise.map(Math.abs));
  const readings = Float64Array.from({length: 64 * noise.length}, (_, j) =>
    Math.cos(tau * j / 64) + 0.85 * noise[j % noise.length] / peak);
  const sizes = [1024, 2048, 4096];
  const captions = sizes.map(n => n.toLocaleString('en-US'));

  Scene.register('why-bearing-length', {
    draw(api, t) {
      const s = api.surface;
      const {w, h, label} = s;
      const c = s.ctx;
      const box = {x: 0, y: 0, w, h};
      const x = w * 0.78;
      const y = h * 0.39;
      const r = Math.min(w * 0.19, h * 0.252, y - label * 1.65);
      const shaft = Math.PI * t;
      const race = 0.45;
      const orbit = 0.65;
      const ball = orbit - race;
      const cage = shaft * race / (2 * orbit);
      const count = 8;
      function disc(u, v, radius, color) {
        c.beginPath();
        c.arc(u, v, radius, 0, tau);
        c.fillStyle = color;
        c.fill();
      }
      function metal(u, v, radius) {
        const gradient = c.createLinearGradient(u - radius, v - radius, u + radius, v + radius);
        gradient.addColorStop(0, s.steel);
        gradient.addColorStop(0.34, s.paper);
        gradient.addColorStop(0.72, s.steel);
        gradient.addColorStop(1, s.ink);
        disc(u, v, radius, gradient);
      }
      d.label(s, box, 'Lab study', w * 0.16, label);
      d.label(s, box, 'Added noise', w * 0.49, label);
      d.label(s, box, 'Schematic', w * 0.83, label);
      metal(x, y, r);
      disc(x, y, r * (orbit + ball), s.ink);
      metal(x, y, r * race);
      disc(x, y, r * 0.29, s.paper);
      disc(x + r * 0.37 * Math.cos(shaft), y + r * 0.37 * Math.sin(shaft), r * 0.06, s.blue);
      for (let i = 0; i < count; i++) {
        const angle = cage + tau * i / count;
        const u = x + r * orbit * Math.cos(angle);
        const v = y + r * orbit * Math.sin(angle);
        metal(u, v, ball * r);
        const spin = -cage * orbit / ball;
        disc(u + r * 0.1 * Math.cos(spin), v + r * 0.1 * Math.sin(spin), r * 0.033, s.ink);
      }
      const end = w * 0.78;
      const mid = h * 0.76;
      const stroke = label * 0.1;
      const span = w * 0.62;
      c.fillStyle = s.steel;
      c.fillRect(end - stroke, y + r, stroke * 2, mid - y - r);
      c.fillStyle = s.orange;
      c.fillRect(end - r * 0.18, y + r * 0.98, r * 0.36, r * 0.16);


      const age = api.since;
      const cycle = d.loop(age, 7.5);
      const index = Math.floor(cycle / 2.5);
      const width = api.stage === 1 ? 0.25 : api.stage === 2
        ? 0.25 + 0.25 * d.ramp(age, 0.65, 0.8) + 0.5 * d.ramp(age, 2.35, 0.95)
        : sizes[index] / sizes[2];
      const pass = cage * count / tau;
      function trace(at, fraction, origin, baseline, scale, color) {
        c.beginPath();
        const offset = d.loop(at * 64, readings.length);
        const alpha = offset % 1;
        const first = Math.floor(offset) + readings.length;
        for (let i = 0; i <= 512 * fraction; i += 4) {
          const j = (first - i) % readings.length;
          const reading = readings[j] * (1 - alpha) + readings[(j + 1) % readings.length] * alpha;
          c.lineTo(origin - span * scale * i / 512, baseline - h * 0.052 * scale * reading);
        }
        c.strokeStyle = color;
        c.lineWidth = color === s.steel ? stroke : stroke * 1.45;
        c.stroke();
      }
      // Show the same noise component separately before it joins the sensor trace.
      const source = Math.floor(d.loop(pass * 64, noise.length));
      c.beginPath();
      for (let i = 0; i <= 128; i += 2) {
        const sample = noise[(source + noise.length - i) % noise.length];
        c.lineTo(w * (0.46 - i * 0.38 / 128), y - h * 0.12 * sample / peak);
      }
      c.strokeStyle = s.teal;
      c.lineWidth = stroke;
      c.stroke();
      c.setLineDash([stroke * 2, stroke * 2]);
      c.beginPath();
      c.moveTo(w * 0.46, y - h * 0.12 * noise[source] / peak);
      c.lineTo(w * 0.49, y);
      c.lineTo(w * 0.49, mid - h * 0.13);
      c.lineTo(end, mid - h * 0.04);
      c.stroke();
      c.setLineDash([]);
      if (width < 1) trace(pass, 1, end, mid, 1, s.steel);
      trace(pass, width, end, mid, 1, s.blue);
      sizes.forEach((size, i) => {
        const fraction = size / sizes[2];
        if (api.stage === 1 || (api.stage === 2 && fraction > width)) return;
        const v = h - label * 0.85;
        const active = width === fraction;
        c.strokeStyle = active ? s.blue : s.steel;
        c.lineWidth = active ? stroke * 1.6 : stroke;

        const tx = w * (0.78 - i * 0.28);
        if (active || (api.stage === 2 && fraction < width && width < fraction * 2)) {
          const edge = end - span * width;
          const bottom = mid + h * 0.104;
          c.beginPath();
          c.moveTo(edge, bottom - stroke * 2);
          c.lineTo(edge, bottom);
          c.lineTo(end, bottom);
          c.lineTo(end, bottom - stroke * 2);
          c.stroke();
        }
        if (active) c.fillRect(tx - label * 1.45, v + label * 0.61, label * 2.9, stroke);
        d.label(s, box, captions[i], tx, v);
      });
      if (api.stage === 2 && width !== 0.25 && width !== 0.5 && width !== 1) {
        c.fillStyle = s.blue;
        c.fillRect(end - width * span, mid - h * 0.1, stroke, h * 0.2);
      }
      if (api.stage === 3) {
        const elapsed = cycle % 2.5;
        const p = d.ramp(elapsed, 0, 2.1);
        const captured = pass - elapsed * count * race / (4 * orbit);
        trace(captured, width, end - p * w * 0.69, mid, 1 - p * 0.95, s.orange);
        c.fillStyle = s.ink;
        c.fillRect(w * 0.025, mid - h * 0.08, w * 0.11, h * 0.16);
        c.fillStyle = s.paper;
        for (let i = 0; i < 4; i++) {
          c.fillRect(w * (0.043 + i * 0.021), mid + h * (0.02 - i * 0.021), w * 0.011, h * (0.03 + i * 0.021));
        }
      }
    },
  });
})();






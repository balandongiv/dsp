// composition: Proportional power squares settle onto a shelf beside a logarithmic ruler.
(() => {
  const d = DspKit;
  const g = G42;
  const j = d.Records.J;
  const tone = d.sample(d.tone(25, 0.2), j.fs, 1);
  const signal = tone.reduce((sum, value) => sum + value ** 2, 0) / tone.length;
  const noise = j.noiseDensity * j.fs / 2;
  const ratio = signal / noise;
  const db = value => 10 * Math.log10(value);
  const powers = [
    {name: '25 Hz tone', value: signal, color: 'blue', fill: 'pale'},
    {name: 'Noise', value: noise, color: 'steel', fill: 'edge'},
  ];

  function areas(s, b, progress, stacked) {
    const l = s.label;
    const shelf = b.y + b.h - 3.9 * l;
    const size = stacked ? Math.min(b.w * 0.32, b.h - 4.8 * l) : 2.9 * l;
    if (stacked) g.line(s, b.x + 0.62 * l, shelf, b.x + b.w - 0.62 * l, shelf, 'edge');
    powers.forEach(({name, value, color, fill}, i) => {
      const x = stacked ? b.x + b.w * (i ? 0.75 : 0.25) : b.x + 2.1 * l;
      const row = b.y + b.h * (i ? 0.72 : 0.28);
      const baseline = stacked ? shelf : row + 1.25 * l;
      const side = size * Math.sqrt(value / noise);
      const lift = (1 - progress) * l * (i ? 0.75 : 1.3);
      const c = s.ctx;
      c.fillStyle = s[fill];
      c.strokeStyle = s[color];
      c.lineWidth = 0.075 * l;
      c.fillRect(x - side / 2, baseline - side - lift, side, side);
      c.strokeRect(x - side / 2, baseline - side - lift, side, side);
      if (stacked) {
        d.label(s, b, name, x, baseline + 1.08 * l, {color});
        d.label(s, b, value.toFixed(2) + ' units²', x, baseline + 2.5 * l, {color});
      } else {
        const labelX = b.x + 4.15 * l;
        d.label(s, b, name, labelX, row - 0.7 * l, {color, align: 'left'});
        d.label(s, b, value.toFixed(2) + ' units²', labelX, row + 0.7 * l, {color, align: 'left'});
      }
    });
  }

  function ruler(s, b, stage, since, t) {
    const l = s.label;
    const centre = b.x + b.w / 2;
    const left = b.x + 0.8 * l;
    const right = b.x + b.w - 0.8 * l;
    const base = b.y + b.h * 0.53;
    const x = value => left + (db(value) + 15) / 30 * (right - left);
    d.label(s, b, 'Power ratio', centre, base - 2.55 * l);
    g.line(s, left, base, right, base, 'ink');
    for (const value of [0.1, 1, 10]) {
      const px = x(value);
      g.line(s, px, base - 0.15 * l, px, base + 0.15 * l, 'ink');
      d.label(s, b, String(value), px, base + 0.95 * l);
    }
    const marker = (value, px, travel, color) => {
      const y = base - (1.02 + 0.27 * (1 - travel)) * l;
      if (travel === 1) {
        g.line(s, px, y + 0.52 * l, px, base, color, true);
        const decibels = String(Math.round(db(value))).replace('-', '−');
        d.label(s, b, decibels + ' dB', px, base + 2.32 * l, {color});
      }
      d.plate(s, String(Number(value.toFixed(2))), px, y, {color});
    };
    if (stage >= 2) {
      const travel = stage === 2 ? d.ramp(since, 0, 1.2) : 1;
      marker(ratio, centre + (x(ratio) - centre) * travel, travel, 'blue');
    }
    if (stage >= 3) marker(10, x(10), d.ramp(since), 'deep');
    const sweep = d.loop(t, 4) / 4;
    g.dot(s, left + (right - left) * sweep, base, 'orange', 0.1);
  }

  Scene.register('part-four-power-ratio', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const m = 0.55 * l;
      const card = {x: m, y: m, w: s.w - 2 * m, h: s.h - 2 * m};
      d.card(s, card);
      const stacked = s.w < 550 || card.w < 18.8 * l;
      const upper = stacked ? {...card, h: card.h * 0.54} : {...card, w: Math.max(10.45 * l, card.w * 0.49)};
      const lower = stacked
        ? {...card, y: card.y + upper.h, h: card.h - upper.h}
        : {...card, x: card.x + upper.w, w: card.w - upper.w};
      areas(s, upper, stage === 1 ? d.ramp(since) : 1, stacked);
      ruler(s, lower, stage, since, t);
    },
  });
})();

// composition: Offshore turbines feed a shoreline comparison through a rippling submarine cable.
Scene.register('hornsea-drop', {
  draw({surface: s, stage, since}, t) {
    const {ctx: c, w, h, label: l} = s;
    const d = DspKit;
    const shore = w * .54;
    const sea = h * .59;
    const base = h * .78;
    const values = [799, 62];
    const age = stage === 1 ? since : 2;
    const mode = stage === 1 ? 0 : stage === 2 ? d.ramp(since) : 1;
    c.save();
    c.lineCap = c.lineJoin = 'round';
    function path(points, fill, color = s.line, width = l * .07) {
      c.beginPath();
      for (const [x, y] of points) c.lineTo(x, y);
      if (fill) {
        c.closePath();
        c.fillStyle = fill;
        c.fill();
      }
      c.strokeStyle = color;
      c.lineWidth = width;
      c.stroke();
    }
    function turbine(x, y, r) {
      c.save();
      c.translate(x, y);
      c.scale(r, r);
      const foot = (sea - y) / r;
      path([[-.07, 0], [.07, 0], [.14, foot], [-.14, foot]], s.card, s.line, .035);
      path([[-.19, foot], [.19, foot]], null, s.deep, .09);
      c.rotate(t * Math.PI * 2 / 3);
      for (let i = 0; i < 3; i++) {
        path([[-.04, 0], [-.105, -.35], [-.02, -1], [.02, -1], [.07, -.33], [.04, 0]], s.card, s.line, .03);
        c.rotate(2 * Math.PI / 3);
      }
      c.beginPath();
      c.arc(0, 0, .12, 0, 2 * Math.PI);
      c.fillStyle = s.deep;
      c.fill();
      c.restore();
    }
    const radius = Math.min(w * .119, h * .17);
    turbine(w * .1, sea - radius * 1.12, radius * .6);
    turbine(w * .43, sea - radius * 1.35, radius * .67);
    turbine(w * .263, sea - radius * 1.77, radius);
    c.fillStyle = s.pale;
    c.fillRect(l * .55, sea, shore, h * .33);
    for (let i = 0; i < 3; i++) {
      const points = [];
      for (let j = 0; j <= 90; j++) {
        const x = l * .55 + shore * j / 90;
        points.push([x, sea + h * (.025 + i * .045) + l * .13 * Math.sin(j / 4 - t + i)]);
      }
      path(points, null, s.line, l * .045);
    }
    const land = [[shore, h * .92], [shore + w * .065, base], [w - l * .55, base], [w - l * .55, h * .92]];
    path(land, s.card, s.edge);
    const cable = [[w * .263, sea], [w * .263, h * .83]];
    for (let i = 0; i <= 100; i++) {
      const u = i / 100;
      const y = h * .83 + mode * h * .056 * Math.sin(6 * Math.PI * u - 3 * t) * Math.sin(Math.PI * u);
      cable.push([w * (.263 + .29 * u), y]);
    }
    cable.push([w * .605, base], [w * .93, base]);
    path(cable, null, s.deep, l * .14);
    const bars = values.map((v, i) => {
      const x = w * (.655 + i * .21);
      const y = base - h * .45 * v / values[0] * d.ramp(age, i, 1);
      const a = w * .048;
      if (age > i) path([[x - a, base], [x - a, y], [x + a, y], [x + a, base]], i ? s.pale : s.mid);
      return {x, y, v};
    });
    if (stage === 3) {
      const p = d.ramp(since);
      const x = w * .76;
      const y = h * .89;
      const a = w * .085;
      const b = h * .046;
      path([[x - a, y - b], [x + a, y - b], [x + a, y + b], [x - a, y + b]], s.card, s.deep);
      bars.forEach(({x: start}, i) => {
        const height = b * 1.5 * values[i] / values[0];
        const pos = start + p * (x + (i - .5) * a - start);
        path([[pos, y + b * .75], [pos, y + b * .75 - height]], null, s.mid, l * .2);
      });
    }
    c.restore();
    d.plate(s, 'Schematic', w * .25, l);
    d.plate(s, 'Power (MW)', w * .76, l);
    for (const {x, y, v} of bars) {
      if (age >= (v === values[0] ? .6 : 1.4)) d.plate(s, String(v), x, y - l);
    }
  },
});

// composition: A travelling forcing marker climbs toward a stationary mode.
(() => {
  const {d, rate, line, dot, text, move} = G61;
  Scene.register('define-resonance', {
    draw({surface: s, stage, since}, t) {
      const l = s.label;
      const x = s.w / 2;
      const y = s.h - 5.6 * l;
      const span = x - 1.5 * l;
      const X = p => x + span * p;
      const Y = p => y - (y - 2.4 * l) / (1 + 16 * p * p);
      text(s, 'Schematic', x, l);
      text(s, 'Response', x - span * 0.65, 2.5 * l);
      line(s, [[X(-1), y], [X(1), y]], s.steel);
      line(s, [[x, y], [x, Y(0)]], s.deep, 0.07, d.DASH);
      const p = stage === 1 ? -1 + 0.78 * Math.min(1, since / 2) : -0.22 * (1 - d.ramp(since, 0, 0.7));
      const path = Array.from({length: 201}, (_, i) => [X(i / 100 - 1), Y(i / 100 - 1)]);
      line(s, path, s.edge, 0.14);
      line(s, path.slice(0, Math.floor((1 + p) * 100) + 1), s.blue, 0.16);
      line(s, [[X(p), y], [X(p), Y(p)]], s.orange, 0.08, d.DASH);
      dot(s, X(p), Y(p), s.orange, 0.25 + 0.05 * Math.sin(t * 4));
      if (stage === 2) {
        line(s, path.slice(88, 113), s.orange, 0.18);
        const q = d.ramp(since, 1, 0.9);
        move(s, rate + ' Hz', X(p), y + l, x - 4 * l, s.h - 1.2 * l, q, s.orange);
        move(s, rate + ' Hz', x, y + 2.6 * l, x + l, s.h - 1.2 * l, q, s.blue);
        if (q === 1) {
          text(s, '÷', x - 1.5 * l, s.h - 1.2 * l);
          text(s, '= ' + rate / rate, x + 4.5 * l, s.h - 1.2 * l);
        }
      } else {
        text(s, 'Forcing rate', 4 * l, y + 2.6 * l, s.orange);
        text(s, rate + ' Hz', X(p), y + l, s.orange);
        text(s, rate + ' Hz', x, y + 2.6 * l, s.blue);
      }
      text(s, 'Natural rate', x + 5.6 * l, y + 2.6 * l);
    },
  });
})();

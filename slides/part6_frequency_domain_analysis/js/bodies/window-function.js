// composition: A vertical scan carries a cosine through a descending taper into its product.
(() => {
  const d = DspKit;
  const {line, dot, text, frame, plot} = G5;
  const E = d.Records.E;
  const wave = Array.from(d.sample(d.tone(E.frequencies[0]), E.fs, E.seconds));
  const weight = Array.from(d.weights('hann', wave.length));
  const product = wave.map((v, i) => v * weight[i]);

  Scene.register('window-function', {
    draw({surface: s, stage, since}, t) {
      const X = frame(s);
      const u = s.label;
      const h = s.h / 3;
      const p = d.loop(since, 3) / 3;
      const names = ['Original sample', 'Weight', 'Weighted sample'];
      const colors = [s.blue, s.teal, s.deep];
      const rows = [wave, weight, product];
      const drop = d.ramp(since, 0, 0.9);
      const last = stage === 1 ? 0 : 2;
      line(s, [[X(p), 1.7 * u], [X(p), (last + 1) * h - 0.6 * u]], s.steel, 0.05, d.DASH);
      for (let i = 0; i <= last; i++) {
        const top = i * h;
        const height = h - 2.4 * u;
        const zero = top + h - 0.65 * u - (i === 1 ? 0 : height / 2);
        const Y = v => zero - v * height / (i === 1 ? 1 : 2);
        text(s, names[i], s.w / 2, top + u, colors[i]);
        line(s, [[X(0), zero], [X(1), zero]], s.grey, 0.06);
        if (stage === 2 && i === 1) {
          const offset = (1 - drop) * 0.45 * u;
          plot(s, weight, X, v => Y(v) - offset, 1, colors[i]);
          dot(s, X(0), Y(0) - offset, s.orange);
        } else if (stage === 2 && i === 2) {
          dot(s, X(0), Y(1 - d.ramp(since, 0.9, 0.8)), s.orange);
        } else {
          plot(s, rows[i], X, Y, stage === 2 ? 1 : p, colors[i], [], true);
        }
      }
      if (stage === 2) dot(s, X(p), h - 0.65 * u, s.orange);
    }
  });
})();

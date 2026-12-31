// composition: Paired time traces hand their rates to a spectrum with displaced maxima.
(() => {
  const d = DspKit;
  const {line, dot, text, frame, plot} = G5;
  const H = d.Records.H;
  const samples = H.samples(1);
  const tones = [10, 11];
  const signals = tones.map(f => Array.from(d.sample(d.tone(f, 1, -Math.PI / 2), H.fs, 1)));
  const frequencies = Array.from({length: 501}, (_, i) => 8 + i / 100);
  const values = Array.from(d.dense(samples, H.fs, frequencies, 'hann'));
  const peaks = values.flatMap((v, i) => v > values[i - 1] && v > values[i + 1] ? [i] : []);

  Scene.register('close-versus-weak', {
    draw({surface: s, stage, since}) {
      const map = frame(s);
      const u = s.label;
      const h = s.h;
      const top = h * 0.46;
      const base = h - 3.3 * u;
      const X = f => map(0.1 + 0.9 * (f - 8) / 5);
      const Y = v => base - v / 1.5 * (base - top);
      const pass = d.loop(since, 3) / 3;
      const colors = [s.blue, s.teal];
      text(s, 'Slowed playback', map(0.5), u);
      text(s, 'Amplitude (units)', map(0.5), top - 0.85 * u);
      text(s, 'Frequency (Hz)', map(0.5), h - u);
      text(s, 'True tones', map(0.24), top + 0.85 * u);
      if (stage === 2) text(s, 'Read peaks', map(0.81), top + 0.85 * u, s.deep);
      for (const f of [8, 9, 10, 11, 12, 13]) text(s, f, X(f), h - 2.35 * u);
      for (const v of [0, 1.5]) text(s, v, map(0.025), Y(v));
      line(s, [[X(8), base], [X(13), base]], s.grey, 0.06);
      const half = (top - 3.3 * u) / 2;
      tones.forEach((f, i) => {
        const center = 1.7 * u + (i + 0.5) * half;
        const color = colors[i];
        const position = q => map(0.16 + 0.84 * q);
        text(s, f + ' Hz', map(0.06), center, color);
        plot(s, signals[i], position, v => center - v * half * 0.4, pass, color, i ? d.DASH : []);
        const drop = stage === 2 ? 1 : d.ramp(since, 3, 0.85);
        line(s, [[X(f), top], [X(f), top + drop * (base - top)]], color, 0.08, d.DASH);
      });
      if (stage === 2) {
        plot(s, values, q => X(8 + 5 * q), Y, d.loop(since, 2.5) / 2.5, s.deep);
        for (const k of peaks) {
          const x = X(frequencies[k]);
          const y = Y(values[k]);
          const drop = d.ramp(since, k / 200, 0.8);
          if (!drop) continue;
          line(s, [[x, y], [x, y + (base - y) * drop]], s.deep, 0.08);
          dot(s, x, y, s.orange);
        }
      }
    }
  });
})();

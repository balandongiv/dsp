Scene.register('why-athlete-record', (() => {
  const TAU = Math.PI * 2;
  const ORIGIN_X = 1515;
  const ORIGIN_Y = 559;
  const TRACK_START = 134;
  const TRACK_END = 1160;
  const BEATS = 49;
  const PLAYBACK_BEAT = 0.35;
  const SPAN = (BEATS - 1) * PLAYBACK_BEAT;
  const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
  const smooth = v => {
    const p = clamp(v);
    return p * p * (3 - 2 * p);
  };
  const slowY = u => 701 - 21 * Math.sin(TAU * 2.5 * u);
  const points = Array.from({ length: BEATS }, (_, i) => {
    const u = i / (BEATS - 1);
    return {
      u,
      x: TRACK_START + (TRACK_END - TRACK_START) * u,
      y: slowY(u) - 8 * Math.sin(i * 2.14),
    };
  });
  let el;
  let current = 1;
  let cueStart = 0;
  let cueProgress = 0;
  let progress = 0;
  let previousCount = -1;
  const attr = (key, name, value) => el[key].setAttribute(name, value);
  const position = (key, x, y, angle = 0) => {
    attr(key, 'transform', 'translate(' + x + ' ' + y + ') rotate(' + angle + ')');
  };

  // Solve joint positions from a stance/swing foot path with fixed bone lengths.
  function stride(side, phase, bob, hipX) {
    const stance = phase < 0.46;
    const p = stance ? phase / 0.46 : (phase - 0.46) / 0.54;
    const ankleX = stance ? 100 - 205 * p : -105 + 205 * smooth(p);
    const ankleY = 210 - bob - (stance ? 0 : 102 * Math.sin(Math.PI * p) ** 1.4);
    const x = ankleX - hipX;
    const y = ankleY - 6;
    const reach = Math.min(229, Math.hypot(x, y));
    const thigh = 120;
    const shin = 110;
    const along = (thigh ** 2 - shin ** 2 + reach ** 2) / (2 * reach);
    const lateral = Math.sqrt(Math.max(0, thigh ** 2 - along ** 2));
    const bearing = Math.atan2(y, x);
    const kneeX = hipX + along * Math.cos(bearing) + lateral * Math.sin(bearing);
    const kneeY = 6 + along * Math.sin(bearing) - lateral * Math.cos(bearing);
    const rotation = (x0, y0, x1, y1) => Math.atan2(x0 - x1, y1 - y0) * 180 / Math.PI;
    position(side + '-thigh', hipX, 6, rotation(hipX, 6, kneeX, kneeY));
    position(side + '-calf', kneeX, kneeY, rotation(kneeX, kneeY, ankleX, ankleY));
    position(side + '-shoe', ankleX, ankleY, stance ? 0 : -27 * Math.sin(TAU * p));
    const swing = Math.cos(TAU * phase);
    position(side + '-arm', -21, -136, 30 * swing + 10);
    position(side + '-forearm', 0, 83, -83 - 12 * swing);
  }

  function record(t) {
    if (current === 1) progress = Math.min(0.32, (t - cueStart) / SPAN);
    if (current === 2) progress = Math.min(1, cueProgress + (t - cueStart) / SPAN);
    if (current === 3) progress = 1;
    const count = Math.min(BEATS, Math.floor(progress * (BEATS - 1)) + 1);
    if (count !== previousCount) {
      attr('dots', 'd', points.slice(0, count).map(p => 'M' + p.x + ' ' + p.y + ' h.01').join(' '));
      previousCount = count;
    }
    const last = points[count - 1];
    const scan = current === 3 ? (t - cueStart) % 4.2 / 4.2 : progress;
    const focus = current === 3 ? points[Math.floor(scan * (BEATS - 1))] : last;
    position('readhead', focus.x, 0);
    attr('readhead', 'opacity', '1');
    attr('tip', 'cy', focus.y);

    // Lower the result plates only when their record length has been reached.
    for (const [name, threshold] of [['two', 0.5], ['four', 1]]) {
      const drop = current > 2 ? 1 : smooth((progress - threshold) * 15 +
        (threshold === 1 && progress === 1 ? (t - cueStart - (1 - cueProgress) * SPAN) * 2.6 : 0));
      attr('result-' + name, 'opacity', current > 1 ? drop : 0);
      position('result-' + name, 0, -18 * (1 - drop));
    }
    const wave = current === 3 ? 0.75 + 0.25 * smooth((t - cueStart) / 0.7) : 0;
    attr('envelope', 'opacity', wave);
    return { last, focus };
  }

  // A heart contraction sends a dot toward the active recording position.
  function telemetry(t, bob, target) {
    const clock = current === 2 ? t - cueStart + cueProgress * SPAN : t - cueStart;
    const beat = clock / PLAYBACK_BEAT;
    const phase = (beat + 0.92) % 1;
    const contract = Math.exp(-(((phase - 0.13) / 0.095) ** 2));
    const scale = 1 - 0.13 * contract;
    attr('heart', 'transform', 'translate(24 -82) scale(' + scale + ')');
    const x0 = ORIGIN_X - 17;
    const y0 = ORIGIN_Y + bob - 84;
    const x1 = x0 - 104;
    const y1 = 640;
    const x2 = 1218;
    const y2 = 702;
    attr('lead', 'd', 'M' + x0 + ' ' + y0 + ' C' + x1 + ' ' + y1 + ' ' +
      x2 + ' ' + y2 + ' ' + target.x + ' ' + target.y);
    const f = clamp((phase - 0.13) / 0.62);
    const q = 1 - f;
    const cubic = (a, b, c, d) => q ** 3 * a + 3 * q ** 2 * f * b + 3 * q * f ** 2 * c + f ** 3 * d;
    position('pulse', cubic(x0, x1, x2, target.x), cubic(y0, y1, y2, target.y));
    attr('pulse', 'opacity', f > 0 && f < 1 ? 1 : 0);
  }

  return {
    setup(api) {
      const ids = ['runner', 'heart', 'pulse', 'lead', 'readhead', 'tip', 'dots', 'slow', 'envelope',
        'result-two', 'result-four'];
      for (const side of ['near', 'far']) {
        for (const part of ['thigh', 'calf', 'shoe', 'arm', 'forearm']) ids.push(side + '-' + part);
      }
      el = Object.fromEntries(ids.map(id => [id, api.slide.querySelector('#why-athlete-record-' + id)]));
      const wave = Array.from({ length: 121 }, (_, i) => {
        const u = i / 120;
        const x = TRACK_START + (TRACK_END - TRACK_START) * u;
        return (i === 0 ? 'M' : 'L') + x + ' ' + slowY(u);
      });
      attr('slow', 'd', wave.join(' '));
      current = 1;
      previousCount = -1;
      progress = 0;
    },

    step(n, api) {
      cueStart = api.stepStarted || 0;
      cueProgress = current === 1 ? progress : 0.32;
      current = n;
    },

    draw(api, t) {
      const phase = (t / 0.94) % 1;
      const bob = -7 * (1 - Math.cos(2 * TAU * phase));
      position('runner', ORIGIN_X, ORIGIN_Y + bob);
      stride('far', (phase + 0.5) % 1, bob, -14);
      stride('near', phase, bob, -3);
      const { last, focus } = record(t);
      telemetry(t, bob, current === 3 ? focus : last);
    },

    dispose() {
      el = null;
    },
  };
})());

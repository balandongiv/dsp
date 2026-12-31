Scene.register('why-redoubt', (() => {
  let parts, step, previous, curve, startPhase;
  // Integral of a progressively increasing schematic frequency.
  const phaseAt = u => 3.4 * u + 12 * u ** 3;
  // Use the slide clock for continuous mechanical motion. Step time controls
  // only the new demonstration. Direct entry and backwards navigation use
  // the same geometry as a completed earlier step.
  function place(id, x, y, rotation) {
    const translation = 'translate(' + x + ' ' + y + ')';
    set(id, 'transform', translation + ' rotate(' + rotation + ')');
  }
  function ease(fraction) {
    const u = clamp(fraction);
    return u * u * (3 - 2 * u);
  }
  function scaleFrom(id, x, y, width, height) {
    const origin = 'translate(' + x + ' ' + y + ')';
    const scale = 'scale(' + width + ' ' + height + ')';
    const back = 'translate(' + (-x) + ' ' + (-y) + ')';
    set(id, 'transform', origin + ' ' + scale + ' ' + back);
  }
  const clamp = x => Math.min(1, Math.max(0, x));
  const set = (id, key, value) => parts[id].setAttribute(key, value);
  const move = (id, x, y) => set(id, 'transform', 'translate(' + x + ' ' + y + ')');
  const show = (id, value) => set(id, 'opacity', value);
  const rotate = (id, angle, x, y) => set(id, 'transform', 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  return {
    setup(api) {
      parts = {};
      for (const id of 'puff0 puff1 puff2 land station sensor mass climb time point record pen'.split(' ')) {
        parts[id] = api.slide.querySelector('#why-redoubt-' + id);
      }
      step = 0;
      previous = 0;
      for (const [id, element] of Object.entries(parts)) {
        if (!element) throw new Error('Missing scene part ' + id);
      }

      curve = [];
      for (let i = 0; i <= 170; i++) {
        const fraction = i / 170;
        const x = 373 + 650 * .85 * fraction;
        const y = 698 - 113 * fraction ** 2;
        curve.push((i ? 'L' : 'M') + x + ' ' + y);
      }
      startPhase = 0;

    },
    step(n, api) {
      if (n === 2) startPhase = api?.stepStarted || 0;
      if (n === step) return;
      previous = step || n;
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      const progress = (n, duration) => step < n ? 0 : previous >= n || step > n ? 1 : clamp(elapsed / duration);

      // The plume drifts independently of the seismic motion. The small
      // clouds remain close to the summit as they dissolve and reform.
      for (let i = 0; i < 3; i++) {
        const age = (t / 5 + i / 3) % 1;
        const x = 1500 + 170 * age;
        const y = 294 - 47 * age;
        move('puff' + i, x, y);
        show('puff' + i, Math.sin(Math.PI * age));
      }

      // A single time coordinate drives the two views. The last section
      // belongs to the quiet interval. The frequency point stays at the
      // end of the climb and the paper continues to advance horizontally.
      const duration = 4;
      const replay = step === 3;
      const age = step === 1 ? t : elapsed;
      const u = clamp(age / duration);
      const climbTime = Math.min(1, u / .85);
      const quiet = step > 1 && climbTime >= 1;
      const frequencyPosition = step === 1 ? 0 : climbTime ** 2;
      const graphX = 373 + 650 * u;
      const graphY = 698 - 113 * frequencyPosition;
      const endX = 373 + 650 * .85;
      const pointX = step === 1 ? 373 : Math.min(graphX, endX);
      move('point', pointX, graphY);
      move('time', graphX, 0);
      show('time', replay ? 1 : 0);

      // Preserve the completed climb during replay. In the initial step
      // only the starting point is visible, with the upper mark as a guide.
      const last = replay ? curve.length : Math.floor(climbTime * 170) + 1;
      const path = curve.slice(0, last);
      if (!replay) path.push('L' + pointX + ' ' + graphY);
      parts.climb.firstElementChild.setAttribute('d', path.join(' '));
      show('climb', step > 1 ? 1 : 0);

      // The slow wave has broad intervals. During the climb the phase
      // advances increasingly fast. These are illustrative screen cycles,
      // with no intermediate measured rate implied by the drawing.
      const phase = step === 1 ? t : phaseAt(climbTime) + startPhase;
      const envelope = step === 1 ? 1 : clamp((1 - climbTime) * 24);
      const shake = 3 * envelope * Math.sin(phase * Math.PI * 2);
      move('land', shake, 0);
      move('station', shake, 0);
      move('sensor', shake, 0);
      move('mass', -shake * 1.7, 0);

      // Before the climb, the moving paper carries a continuous slow
      // wave. At the transition retain the instantaneous phase so that
      // the trace and sensor start the acceleration in sync.
      const tape = [];
      const limit = step === 1 ? 480 : Math.floor(u * 480);
      for (let i = 0; i <= limit; i++) {
        const fraction = i / 480;
        const x = 125 + 905 * fraction;
        const position = Math.min(1, fraction / .85);
        const cycle = step === 1 ? t - 4 * (1 - fraction) : startPhase + phaseAt(position);
        const amplitude = step === 1 ? 1 : clamp((1 - position) * 24);
        const y = 797 - 29 * amplitude * Math.sin(2 * Math.PI * cycle);
        tape.push((i ? 'L' : 'M') + x + ' ' + y);
      }
      const penX = step === 1 ? 1030 : 125 + 905 * u;
      const penY = quiet ? 797 : 797 - 29 * envelope * Math.sin(2 * Math.PI * phase);
      tape.push('L' + penX + ' ' + penY);
      parts.record.firstElementChild.setAttribute('d', tape.join(' '));
      move('pen', penX, 0);
      parts.pen.lastElementChild.setAttribute('cy', penY);

    },
    dispose() {
      parts = null;
    }
  };
})());

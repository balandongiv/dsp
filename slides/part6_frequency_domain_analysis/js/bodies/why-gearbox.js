Scene.register('why-gearbox', (() => {
  let parts;
  let step = 1;
  let previous = 0;
  let lastTime = 0;
  let startTime = 0;
  let initial = [];
  let state = [];
  let reduced = false;

  // Keep the current progress on a key press, including interrupted transitions.
  function startChannels(count) {
    initial = Array(count).fill(0);
    state = initial.slice();
  }

  function progress(index, target, delay, duration) {
    const age = Math.max(0, lastTime - startTime);
    const fraction = reduced ? 1 : ease((age - delay) / duration);
    const start = initial[index];
    state[index] = start + fraction * (target - start);
    return state[index];
  }

  function phase(time, period, offset = 0) {
    return reduced ? 0 : Math.sin((time / period + offset) * 2 * Math.PI);
  }

  function rotate(name, angle, x, y) {
    move(name, 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  }

  function scaleAt(name, factorX, factorY, x, y) {
    const origin = 'translate(' + x + ' ' + y + ')';
    const restore = 'translate(' + -x + ' ' + -y + ')';
    move(name, origin + ' scale(' + factorX + ' ' + factorY + ') ' + restore);
  }

  function translate(name, x, y) {
    move(name, 'translate(' + x + ' ' + y + ')');
  }

  function reveal(name, value) {
    show(name, clamp(value));
    set(name, 'visibility', value > 0 ? 'visible' : 'hidden');
  }

  // A direct jump starts with earlier steps in their settled positions.
  function enterStep(next, api) {
    const old = previous;
    previous = next;
    step = next;
    startTime = api.stepStarted;
    initial = state.slice();
    if (!old || Math.abs(next - old) > 1) {
      initial = initial.map((value, index) => index < next - 1 ? 1 : 0);
    }
  }
  const clamp = x => Math.max(0, Math.min(1, x));
  const ease = x => clamp(x) ** 2 * (3 - 2 * clamp(x));
  const set = (name, key, value) => parts[name].setAttribute(key, value);
  const show = (name, value) => set(name, 'opacity', value);
  const move = (name, value) => set(name, 'transform', value);

  return {
    setup(api) {
      parts = {};
      startChannels(3);
      previous = 0;
      for (const node of api.slide.querySelectorAll('[id^="why-gearbox-"]')) {
        parts[node.id.slice(12)] = node;
      }
    },
    step(n, api) {
      enterStep(n, api);
    },
    draw(api, t, dt) {
      lastTime = t;
      reduced = api.reducedMotion === true;
      // Teeth share a pitch. The small wheel starts with a space
      // between teeth at the contact point of the larger wheel.
      const shaftDegrees = reduced ? 0 : 120 * t;
      const gearRatio = 24 / 20;
      const largeAngle = shaftDegrees;
      const smallAngle = 9 - largeAngle * gearRatio;
      move('large', 'translate(1276 530) rotate(' + largeAngle + ')');
      move('small', 'translate(1540 530) rotate(' + smallAngle + ')');
      rotate('shaft', shaftDegrees, 1276, 530);

      // A stationary outer race and rolling contact on the inner
      // race determine the orbit and spin of the rolling elements.
      const pitchRadius = 73;
      const ballRadius = 12;
      const innerRadius = pitchRadius - ballRadius;
      const cageAngle = shaftDegrees * innerRadius / (2 * pitchRadius);
      rotate('cage', cageAngle, 1276, 530);
      const rollingAngle = -cageAngle * (pitchRadius / ballRadius + 1);
      for (let index = 0; index < 12; index++) {
        const ball = parts['ball' + index];
        const orbit = 'rotate(' + index * 30 + ' 1276 530)';
        const spin = 'rotate(' + rollingAngle + ' 1276 457)';
        ball.setAttribute('transform', orbit + ' ' + spin);
      }
      translate('oil', phase(t, 2.3) * 4, 0);

      // The recorder advances across the full interval before returning
      // the chronology cursor to the earlier selected-band observation.
      const overall = progress(0, 1, 0, 3);
      const earlier = progress(1, step >= 2 ? 1 : 0, 0, 1.6);
      const comparison = progress(2, step >= 3 ? 1 : 0, 0, 2.4);
      const width = 760;
      const start = 190;
      const peakEnd = 463;
      const end = start + width;
      const cursor = start + overall * width - earlier * (end - peakEnd);
      const guide = start + width * comparison;

      // Keep both records in place. A narrow clip reveals the paper
      // behind each pen while preserving the size of the schematic peaks.
      const length = width * overall;
      const flatPath = 'M190 686H' + (start + length);
      parts.rmsTrace.firstElementChild.setAttribute('d', flatPath);
      translate('rmsPen', length, 0);
      reveal('band', earlier);
      translate('cursor', cursor - start, 0);
      reveal('cursor', 1 - comparison);
      reveal('rmsGuide', comparison);
      reveal('bandGuide', comparison);
      translate('rmsGuide', guide - start, 0);
      translate('bandGuide', guide - start, 0);
      // The second pen traces the earlier peaks before the comparison
      // guides run. Its position and the displayed path share vertices.
      const traceEnd = peakEnd + (end - peakEnd) * comparison;
      const tip = start + (traceEnd - start) * earlier;
      let path = 'M190 812';
      let height = 812;
      let last = start;
      const vertices = [
        [345, 812], [360, 781], [375, 812], [389, 812],
        [404, 781], [419, 812], [433, 812], [448, 781],
        [463, 812], [950, 812],
      ];
      for (const [next, level] of vertices) {
        const fraction = clamp((tip - last) / (next - last));
        height += (level - height) * fraction;
        path += 'L' + Math.min(tip, next) + ' ' + height;
        if (tip <= next) break;
        last = next;
      }
      parts.bandTrace.firstElementChild.setAttribute('d', path);
      translate('bandPen', tip - start, height - 812);
    },
    dispose() {
      parts = null;
    },
  };
})());

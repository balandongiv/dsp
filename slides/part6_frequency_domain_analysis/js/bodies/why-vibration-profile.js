(() => {
  const names = 'plate wire low high cursor bandwidth boundary'.split(' ');
  const parts = Object.create(null);
  let currentStep = 1;
  let previousStep = 1;
  let lastFrame = null;
  let startFrame = null;
  let firstFrame = true;
  let startTime = 0;

  function clamp(value) {
    return Math.max(0, Math.min(value, 1));
  }

  function ease(value) {
    const progress = clamp(value);
    return progress * progress * (3 - 2 * progress);
  }

  function interpolate(from, to, progress) {
    return from + (to - from) * progress;
  }

  function set(name, attribute, value) {
    const element = parts[name];
    const serialized = String(value);
    if (element.getAttribute(attribute) !== serialized) {
      element.setAttribute(attribute, serialized);
    }
  }

  function move(name, x, y) {
    set(name, 'transform', 'translate(' + x + ' ' + y + ')');
  }

  function reveal(name, fraction) {
    set(name, 'opacity', clamp(fraction));
    set(name, 'visibility', fraction <= 0 ? 'hidden' : 'visible');
  }

  // A direct jump starts with the preceding result already in place.
  // On normal navigation the first frame inherits the actual displayed pose.
  function enterStep(number, api) {
    if (number === currentStep && !firstFrame) return;
    previousStep = currentStep;
    currentStep = number;
    startTime = api.stepStarted;
    startFrame = lastFrame;
    if (firstFrame || Math.abs(previousStep - number) > 1) {
      startFrame = null;
      previousStep = Math.max(1, number - 1);
    }
    firstFrame = false;
  }

  function transition(time, duration) {
    const elapsed = Math.max(0, time - startTime);
    return ease(elapsed / duration);
  }

  function fromPose(key, fallback) {
    if (startFrame && Number.isFinite(startFrame[key])) {
      return startFrame[key];
    }
    return fallback;
  }

  function stageProgress(number, time, duration) {
    if (currentStep < number) return 0;
    if (currentStep > number) return 1;
    return transition(time, duration);
  }

  function setup(api) {
    for (const name of names) {
      const selector = '#why-vibration-profile-' + name;
      const element = api.slide.querySelector(selector);
      if (!element) throw new Error('Missing scene part ' + selector);
      parts[name] = element;
    }
    currentStep = 1;
    previousStep = 1;
    firstFrame = true;
    lastFrame = null;
    startFrame = null;
    startTime = 0;
  }

  function dispose() {
    for (const name of names) delete parts[name];
    startFrame = null;
    lastFrame = null;
    firstFrame = true;
  }

  const centre = 1405;
  const leftLimit = 1060;
  const rightLimit = 1750;

  function platformMotion(t) {
    // The two-second cycle is a screen timing. The irregular excursions
    // illustrate movement without specifying a vibration test profile.
    const cycle = Math.PI * t;
    const travel = 7 * Math.sin(cycle);
    const irregularity = 3 * Math.sin(5 * cycle + .5) + 2 * Math.cos(7 * cycle);
    const offset = travel + irregularity;
    move('plate', 0, offset);
    const cable = parts.wire.firstElementChild;
    const start = 507 + offset;
    const bend = 501 + offset * .7;
    cable.setAttribute('d', 'M1593 ' + start + 'C1740 ' + bend + ' 1755 589 1617 668');
  }

  function cursorPosition(t) {
    const elapsed = Math.max(0, t - startTime);
    const initial = fromPose('x', centre);
    if (currentStep === 1) {
      const fraction = (1 - Math.cos(t * 1.4)) / 2;
      const scan = interpolate(leftLimit + 20, centre, fraction);
      return interpolate(initial, scan, transition(t, .45));
    }
    if (currentStep === 2) {
      return interpolate(initial, centre, transition(t, .7));
    }
    const fraction = (1 - Math.cos(elapsed * 1.15)) / 2;
    const scan = interpolate(centre + 65, rightLimit - 65, fraction);
    return interpolate(initial, scan, transition(t, 1));
  }

  // Both range brackets share the fixed divider. Only their outer ends
  // move, so the frequency mark stays stationary during the extension.
  function ranges(t) {
    const fraction = currentStep === 2 ? ease((t - startTime - .7) / 1.6) : stageProgress(2, t, 1);
    reveal('boundary', stageProgress(2, t, .7));
    for (const side of ['low', 'high']) {
      reveal(side, fraction);
      const distance = (rightLimit - centre) * fraction;
      const end = side === 'low' ? -distance : distance;
      const bracket = parts[side].firstElementChild;
      bracket.setAttribute('d', 'M1405 385v-22h' + end + 'v22');
    }
  }

  function draw(api, t, dt) {
    platformMotion(t);
    const x = cursorPosition(t);
    move('cursor', x, 0);
    ranges(t);
    const width = stageProgress(3, t, 1);
    move('bandwidth', x, 0);
    reveal('bandwidth', width);
    const half = 55 * width;
    const span = 'M' + -half + ' 444v14H' + half + 'v-14';
    parts.bandwidth.firstElementChild.setAttribute('d', span);
    lastFrame = { x };
  }

  Scene.register('why-vibration-profile', {
    setup,
    step: enterStep,
    draw,
    dispose
  });
})();

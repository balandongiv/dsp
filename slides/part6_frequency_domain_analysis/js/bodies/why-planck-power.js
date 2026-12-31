(() => {
  const names = 'turn scope pointer observed spacecraft'.split(' ');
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
      const selector = '#why-planck-power-' + name;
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

  const fullRotationSeconds = 8;
  const wideAngle = 90;
  const narrowAngle = 6;
  const rulerStart = 875;
  const rulerEnd = 1345;
  const tubeBottom = 712;
  const observedFraction = 0.9;

  function windowPosition(time) {
    const elapsed = Math.max(0, time - startTime);
    if (currentStep === 1) return 0;
    if (currentStep === 2) {
      const initial = fromPose('position', 0);
      return interpolate(initial, 1, transition(time, 3));
    }
    const initial = fromPose('position', 1);
    const sweep = (1 + Math.cos(elapsed * 1.2)) / 2;
    return interpolate(initial, sweep, transition(time, 1));
  }

  function updateWindow(position, time) {
    const angle = interpolate(wideAngle, narrowAngle, position);
    const radiusRatio = angle / wideAngle;
    const x = interpolate(rulerStart, rulerEnd, position);
    const drift = 7 * Math.sin(time * 1.4);
    const y = 649 - 52 * Math.sin(position * Math.PI) + drift;
    const translation = 'translate(' + x + ' ' + y + ')';
    const scaling = 'scale(' + radiusRatio + ')';
    set('scope', 'transform', translation + ' ' + scaling);
    move('pointer', x, 0);

    // Keep the viewing rim readable even at the smallest angular scale.
    const rings = parts.scope.children;
    rings[0].setAttribute('stroke-width', 12 / radiusRatio);
    rings[1].setAttribute('stroke-width', 6 / radiusRatio);
  }

  function updateLevel(time) {
    const progress = stageProgress(2, time, 3);
    const heightFraction = interpolate(1, observedFraction, progress);
    const anchor = 'translate(0 ' + tubeBottom + ')';
    const scale = 'scale(1 ' + heightFraction + ')';
    const restore = 'translate(0 ' + -tubeBottom + ')';
    set('observed', 'transform', anchor + ' ' + scale + ' ' + restore);
  }

  function draw(api, t, dt) {
    // All angles refer to the schematic sky. The observation remains at its
    // final height while the window returns to larger angular scales.
    const degrees = 360 * (t % fullRotationSeconds) / fullRotationSeconds;
    set('turn', 'transform', 'rotate(' + degrees + ' 1110 926)');
    const position = windowPosition(t);
    updateWindow(position, t);
    updateLevel(t);
    const offset = 9 * Math.sin(t * .55);
    const flight = 'translate(' + (1325 + offset) + ' 366) rotate(-12)';
    set('spacecraft', 'transform', flight);
    lastFrame = { position };
  }

  Scene.register('why-planck-power', {
    setup,
    step: enterStep,
    draw,
    dispose
  });
})();

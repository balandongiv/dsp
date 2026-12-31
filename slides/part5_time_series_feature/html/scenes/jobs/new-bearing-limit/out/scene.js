Scene.register('new-bearing-limit', (() => {
  const READ_TIME = 2.15;
  const GATE_TIME = 0.74;
  const ROUTE_TIME = 2.15;
  const TAU = Math.PI * 2;
  const LOAD_CYCLE = 5.65;

  let parts;
  let currentStep = 1;
  let changedAt = 0;
  let elapsedAtChange = 0;
  let lastFrame = 0;
  let trainingStart = READ_TIME;
  let oldGate = 0;
  let lastGate = 0;

  function clamp(n) {
    return Math.max(0, Math.min(1, n));
  }

  function mix(a, b, amount) {
    return a + (b - a) * amount;
  }

  function smooth(n) {
    const p = clamp(n);
    return p * p * (3 - 2 * p);
  }

  function transform(element, x, y, angle = 0) {
    element.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2)
      + ') rotate(' + angle.toFixed(2) + ')');
  }

  function visible(element, alpha) {
    element.setAttribute('opacity', clamp(alpha).toFixed(3));
  }

  function inlet(progress) {
    const x = mix(1785, 960, progress);
    const y = 489 + 39 * Math.pow(progress, 3);
    return { x, y };
  }

  function exit(progress, direction) {
    return {
      x: 960 + direction * 534 * progress,
      y: 528 + 111 * (0.46 * progress + 0.54 * progress * progress),
    };
  }

  function drawBearing(wheel, point, alpha, t, direction) {
    const movingDistance = direction * (point.x - 960);
    transform(wheel.body, point.x, point.y);
    visible(wheel.body, alpha);
    wheel.tread.setAttribute('transform', 'rotate(' + (movingDistance * 0.9).toFixed(2) + ')');
    // The drive shaft spins clockwise independently of the outer housing.
    wheel.shaft.setAttribute('transform', 'rotate(' + ((t * 99) % 360).toFixed(2) + ')');
    wheel.cage.setAttribute('transform', 'rotate(' + ((t * 37) % 360).toFixed(2) + ')');
  }

  function recordFall(node, elapsed, direction, delay, alpha) {
    const p = clamp((elapsed - delay) / 1.25);
    const across = smooth(p);
    const x = 960 + direction * 531 * across;
    const y = 581 + 126 * p * p - 30 * Math.sin(Math.PI * p);
    const dropping = smooth(p / 0.12) * smooth((1 - p) / 0.11);
    transform(node, x, y, direction * 8 * Math.sin(p * Math.PI * 2));
    visible(node, alpha * dropping);
  }

  function drawOriginal(t, elapsed, accepted, exitProgress) {
    const rolling = smooth(elapsed / READ_TIME);
    const incoming = inlet(rolling);
    let point = incoming;
    if (accepted && rolling >= 1) point = exit(exitProgress, -1);
    drawBearing(parts.original, point, 1, t, 1);

    const wrong = accepted ? 1 - smooth((elapsed - elapsedAtChange) / 0.38) : 1;
    const cycleStart = READ_TIME - 0.12;
    const initial = elapsed - cycleStart;
    const cycle = elapsed < cycleStart ? initial : initial % 2.72;
    visible(parts.same, wrong * (0.58 + 0.42 * smooth((elapsed - 1.15) / 0.8)));
    recordFall(parts.leaks[0], cycle, -1, 0.02, wrong);
    recordFall(parts.leaks[1], cycle, 1, 0.34, wrong);

    for (const [index, record] of parts.originalRecords.entries()) {
      const attached = accepted && rolling >= 1;
      const deployed = smooth(exitProgress * 7 - index * 0.18);
      const x = point.x + 63 + index * 13;
      const y = point.y + 43 + index * 8;
      transform(record, x, y, -5 + 5 * index);
      visible(record, attached ? deployed : 0);
    }
  }

  function drawHeld(t, elapsed, open) {
    const delayed = elapsed - 0.43;
    const progress = smooth(delayed / READ_TIME);
    const distance = smooth((delayed - READ_TIME - 0.17) / ROUTE_TIME);
    const point = progress < 1 ? inlet(progress) : exit(distance, 1);
    const appearing = open ? smooth(delayed / 0.31) : 0;
    drawBearing(parts.held, point, appearing, t + 0.44, 1);
    for (const [index, record] of parts.heldRecords.entries()) {
      const x = point.x - 65 - index * 12;
      const y = point.y + 40 + index * 8;
      transform(record, x, y, 5 - 5 * index);
      visible(record, appearing * smooth((delayed - READ_TIME) * 4 - index * 0.13));
    }
    return progress;
  }

  return {
    setup(api) {
      const find = name => api.slide.querySelector('#new-bearing-limit-' + name);
      const wheel = key => ({
        body: find('bearing-' + key),
        shaft: find('shaft-' + key),
        cage: find('bearing-cage-' + key),
        tread: find('bearing-tread-' + key),
      });
      parts = {
        original: wheel('source'),
        held: wheel('held'),
        gate: find('gate-arm'),
        same: find('reader-link'),
        leaks: [find('leak-l'), find('leak-r')],
        originalRecords: [0, 1, 2].map(index => find('train-record-' + index)),
        heldRecords: [0, 1, 2].map(index => find('held-record-' + index)),
      };
      currentStep = 1;
      changedAt = 0;
      elapsedAtChange = 0;
      lastFrame = 0;
      lastGate = 0;
      oldGate = 0;
      trainingStart = READ_TIME;
    },

    step(n, api) {
      if (n === currentStep) return;
      const moment = api.stepStarted ?? lastFrame;
      elapsedAtChange = Math.max(0, elapsedAtChange + moment - changedAt);
      changedAt = moment;
      oldGate = lastGate;
      currentStep = n;
      if (n === 1) elapsedAtChange = 0;
      if (n === 2 || (n === 3 && lastFrame === 0)) {
        trainingStart = Math.max(READ_TIME, elapsedAtChange + 0.49);
      }
    },

    draw(api, t) {
      if (!parts) return;
      lastFrame = t;
      const elapsedOnStep = Math.max(0, t - changedAt);
      const elapsed = elapsedAtChange + elapsedOnStep;
      const grouping = currentStep >= 2;
      const launchTraining = Math.max(READ_TIME, currentStep === 2 ? elapsedAtChange + 0.49 : READ_TIME);
      const trainingRun = grouping ? smooth((elapsed - trainingStart) / ROUTE_TIME) : 0;
      const testStart = Math.max(0, READ_TIME + GATE_TIME - elapsedAtChange);
      const testElapsed = elapsedOnStep - testStart;
      const headedToTest = currentStep === 3;
      const heldProgress = drawHeld(t, testElapsed, headedToTest);
      drawOriginal(t, elapsed, grouping, trainingRun);

      // Brief hand-off pause with both record packets held on their own routes.
      // Shaft and carriage-cage rotation continue at the two sorting bins.
      const swingToTest = headedToTest ? smooth((heldProgress - 0.57) / 0.4) : 0;
      const gateTarget = grouping ? mix(54, -54, swingToTest) : 0;
      const swivel = smooth(elapsedOnStep / GATE_TIME);
      lastGate = mix(oldGate, gateTarget, swivel);
      parts.gate.setAttribute('transform', 'rotate(' + lastGate.toFixed(2) + ' 960 594)');
    },

    dispose() {
      parts = null;
    },
  };
})());

Scene.register('why-rms', (() => {
  const slideId = 'why-rms';

  const TAU = Math.PI * 2;
  const parts = new Map();
  let stepNumber = 1;

  function part(slide, name) {
    const id = slideId + '-' + name;
    const element = slide.querySelector('#' + id);
    if (!element) {
      throw new Error('Missing scene element: ' + id);
    }
    parts.set(name, element);
    return element;
  }

  function attr(name, key, value) {
    parts.get(name).setAttribute(key, value);
  }

  function fixed(number) {
    return number.toFixed(3);
  }

  function clamp(value) {
    return Math.min(1, Math.max(0, value));
  }

  function smooth(value) {
    const phase = clamp(value);
    return phase * phase * (3 - 2 * phase);
  }

  function wrap(value, period) {
    return ((value % period) + period) % period;
  }

  function elapsed(api, time) {
    const started = api.stepStarted ?? 0;
    return Math.max(0, time - started);
  }

  function translate(name, x, y) {
    attr(name, 'transform', 'translate(' + fixed(x) + ' ' + fixed(y) + ')');
  }

  function rotate(name, angle, x, y) {
    attr(name, 'transform', 'rotate(' + fixed(angle) + ' ' + x + ' ' + y + ')');
  }

  function reveal(name, opacity) {
    attr(name, 'visibility', opacity > 0 ? 'visible' : 'hidden');
    attr(name, 'opacity', fixed(opacity));
  }

  // Speeds and displacements are in screen units. The rotor is deliberately
  // slow enough to follow from the back of a lecture hall. The exposure clock
  // represents the convention's duration without presenting an elapsed reading.
  const turnsPerSecond = 1.17;
  const motorPhaseOffset = Math.PI * 0.16;
  const clockPeriod = 14;
  const clockCentre = { x: 918, y: 359 };
  const rotorCentre = { x: 1485, y: 545 };
  const toolCentre = { x: 1485, y: 589 };
  const grip = { x: 1416, y: 489 };
  const coupling = { x: 1568, y: 528 };
  const nose = { x: 1485, y: 715 };
  const stroke = 4.8;
  const farElbow = { x: 1269, y: 489 };
  const nearElbow = { x: 1282, y: 516 };

  let previousStep = 0;

  function motor(t) {
    const phase = wrap(t * turnsPerSecond * TAU + motorPhaseOffset, TAU);

    // The counterweight pulls the body into a small oscillation in the
    // cutaway plane. The average pose stays fixed against the stone.
    const angle = Math.sin(phase) * 1.03;
    const x = Math.cos(phase) * 2.65;
    const y = Math.sin(phase + 0.34) * 1.6;

    // The reciprocating assembly lags the rotor and stays within its bore.
    // The clock has a separate, steady rhythm representing duration.
    const ram = Math.sin(phase - 0.92) * stroke;
    return { phase, angle, x, y, ram };
  }

  function movePoint(point, pose) {
    const angle = pose.angle * TAU / 360;
    const x = point.x - toolCentre.x;
    const y = point.y - toolCentre.y;
    const sine = Math.sin(angle);
    const cosine = Math.cos(angle);

    return {
      x: toolCentre.x + pose.x + x * cosine - y * sine,
      y: toolCentre.y + pose.y + x * sine + y * cosine,
    };
  }

  function deltaFromTool(point, pose, fraction) {
    const moved = movePoint(point, pose);
    return {
      x: (moved.x - point.x) * fraction,
      y: (moved.y - point.y) * fraction,
    };
  }

  function drawHousing(pose) {
    const transform = [
      'translate(' + fixed(pose.x) + ' ' + fixed(pose.y) + ')',
      'rotate(' + fixed(pose.angle) + ' ' + toolCentre.x + ' ' + toolCentre.y + ')',
    ].join(' ');

    attr('hammer-body', 'transform', transform);
    rotate('rotor', pose.phase * 360 / TAU, rotorCentre.x, rotorCentre.y);
    translate('piston', 0, pose.ram);
  }

  function drawReturnSpring(offset) {
    // The lower spring seat is anchored in the housing. The upper seat follows
    // the piston. Individual turns keep their lateral pitch on compression.
    const low = 695;
    const high = 660 + offset;
    const coils = 8;
    const spring = ['M', 1485, fixed(high - 2)];
    for (let index = 0; index <= coils; index++) {
      const height = high + (low - high) * index / coils;
      const x = index === 0 || index === coils ? 1485 : index % 2 ? 1495 : 1475;
      spring.push('L', x, fixed(height));
    }

    attr('spring', 'd', spring.join(' '));
  }

  function drawChisel(pose) {
    // Deflect the shaft's upper collar with the tool but leave the chisel's
    // actual contact at y=766 planted on the face of the stone.
    const shift = deltaFromTool(nose, pose, 0.76);
    const headX = 1485 + shift.x;
    const headY = 710 + shift.y;
    const collar = [
      'M', fixed(headX - 17), fixed(headY),
      'H', fixed(headX + 17),
      'L', fixed(headX + 17), 739,
      'L', 1492, 750,
      'L', 1489, 765,
      'L', 1482, 766,
      'L', 1476, 749,
      'L', fixed(headX - 17), 741,
      'Z',
    ].join(' ');

    attr('chisel-shaft', 'd', collar);
    attr('chisel-groove', 'x1', fixed(headX - 6));
    attr('chisel-groove', 'y1', fixed(headY + 16));
    attr('chisel-groove', 'x2', fixed(1479 + shift.x * 0.5));
  }

  function forearmTransform(elbow, hand, delta) {
    // The grip end follows the handle, while motion decreases to zero at the
    // elbow. This affine map keeps the glove and cuff connected to the forearm.
    const vx = hand.x - elbow.x;
    const vy = hand.y - elbow.y;
    const denominator = vx * vx + vy * vy;
    const horizontal = vx / denominator;
    const vertical = vy / denominator;
    const a = 1 + delta.x * horizontal;
    const b = delta.y * horizontal;
    const c = delta.x * vertical;
    const d = 1 + delta.y * vertical;
    const e = -delta.x * (horizontal * elbow.x + vertical * elbow.y);
    const f = -delta.y * (horizontal * elbow.x + vertical * elbow.y);
    return 'matrix(' + [a, b, c, d, e, f].map(n => n.toFixed(6)).join(' ') + ')';
  }

  function drawHands(pose) {
    const nearShift = deltaFromTool(grip, pose, 0.82);
    attr('near-forearm', 'transform', forearmTransform(nearElbow, grip, nearShift));

    const farGrip = { x: 1395, y: 484 };
    const farShift = deltaFromTool(farGrip, pose, 0.62);
    attr('far-hand', 'transform', forearmTransform(farElbow, farGrip, farShift));

    // The helmet stays nearly still and follows a slower postural rhythm.
    // A fraction of a pixel at the neck keeps the eyes on the contact point.
    const headAngle = -pose.angle * 0.17;
    rotate('head', headAngle, 1206, 420);
  }

  function drawHose(pose, t) {
    const inlet = movePoint(coupling, pose);
    const kink = Math.sin(t * 1.32 - 1.65) * 1.25;
    const hose = [
      'M', fixed(inlet.x), fixed(inlet.y),
      'C', fixed(1669 + pose.x * 0.26), fixed(484 + pose.y * 0.38),
      1678, fixed(561 + kink), 1736, fixed(589 + kink * 0.6),
      'S', 1848, 597, 1924, 556,
    ].join(' ');

    attr('hose-outline', 'd', hose);
    attr('hose-core', 'd', hose);
  }

  function drawClock(api, t) {
    const isShown = stepNumber >= 2;
    const isEntering = previousStep === 1;
    const opacity = isShown ? (isEntering ? smooth(elapsed(api, t) / 0.46) : 1) : 0;

    // Only opacity is tied to the step. Moving forward or back never rewinds
    // the clock hand, the counterweight or the piston.
    reveal('exposure-clock', opacity);
    const clockAngle = wrap(t / clockPeriod, 1) * 360;
    rotate('clock-hand', clockAngle, clockCentre.x, clockCentre.y);
  }

  return {
    setup(api) {
      const names = [
        'hammer-body', 'rotor', 'piston', 'spring', 'chisel-shaft', 'chisel-groove',
        'near-forearm', 'far-hand', 'head', 'hose-outline', 'hose-core',
        'exposure-clock', 'clock-hand',
      ];
      names.forEach(name => part(api.slide, name));
      reveal('exposure-clock', 0);
      stepNumber = 1;
      previousStep = 0;
    },

    step(n) {
      if (stepNumber !== n) {
        previousStep = stepNumber;
        stepNumber = n;
      }

      // Removing a later-step part also updates the scene while it is paused.
      if (stepNumber < 2) {
        reveal('exposure-clock', 0);
      }
    },

    draw(api, t) {
      if (parts.size === 0) {
        return;
      }
      const pose = motor(t);
      drawHousing(pose);
      drawReturnSpring(pose.ram);
      drawChisel(pose);
      drawHands(pose);
      drawHose(pose, t);
      drawClock(api, t);
    },

    dispose() {
      stepNumber = 1;
      previousStep = 0;
      parts.clear();
    },
  };

})());

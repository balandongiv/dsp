Scene.register('why-extremes', (() => {
  const slideId = 'why-extremes';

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

  // Coordinates match the profile from the dam approach to the hut plinth.
  // Lengths below are display pixels. Neither this walk nor the cursor has a
  // real-world distance or speed calibration.
  const profile = [
    [961, 649], [1013, 618], [1068, 571], [1128, 538], [1187, 488],
    [1235, 478], [1286, 443], [1321, 432], [1436, 432],
  ];
  const track = profile.reduce((segments, point, index) => {
    if (index === 0) {
      return [{ x: point[0], y: point[1], distance: 0 }];
    }
    const previous = segments[index - 1];
    const [x, y] = point;
    const distance = previous.distance + Math.hypot(x - previous.x, y - previous.y);
    segments.push({ x, y, distance });
    return segments;
  }, []);

  const start = 15;
  const end = track[track.length - 2].distance + 5;
  const routeLength = end - start;
  const halfCycle = 25;
  const walkDuration = 6.45;
  const turnDuration = 0.38;
  const passDuration = walkDuration + turnDuration;
  const cursorRate = routeLength / walkDuration;

  let stepWasSet = false;
  let previousStep = 0;
  let returningFirst = false;

  function pointAt(distance) {
    const length = track[track.length - 1].distance;
    const bounded = Math.max(0, Math.min(distance, length));
    for (let index = 1; index < track.length; index++) {
      const a = track[index - 1];
      const b = track[index];
      if (bounded <= b.distance) {
        const fraction = (bounded - a.distance) / (b.distance - a.distance);
        return {
          x: a.x + (b.x - a.x) * fraction,
          y: a.y + (b.y - a.y) * fraction,
          slope: Math.atan2(b.y - a.y, b.x - a.x) * 360 / TAU,
        };
      }
    }
    return { ...track[track.length - 1], slope: 0 };
  }

  function walkProgress(fraction) {
    // The mid-pass pace is constant. Ease only the start and stop so the
    // surveyor can turn at rest. The approach starts from the same fixed ground
    // position on every circuit.
    const edge = 0.095;
    if (fraction < edge) {
      return fraction * fraction / (2 * edge * (1 - edge));
    }
    if (fraction <= 1 - edge) {
      return (fraction - edge / 2) / (1 - edge);
    }
    const left = 1 - fraction;
    return 1 - left * left / (2 * edge * (1 - edge));
  }

  function route(t) {
    const clock = t + (returningFirst ? passDuration : 0);
    const pass = Math.floor(clock / passDuration);
    const age = wrap(clock, passDuration);
    const direction = pass % 2 === 0 ? 1 : -1;
    const progress = walkProgress(clamp(age / walkDuration));
    const origin = direction > 0 ? start : end;
    const directionBlend = smooth((age - walkDuration) / turnDuration);
    const turn = 1 - 2 * directionBlend;
    return {
      direction,
      turn,
      origin,
      travelled: progress * routeLength,
      cursor: origin + direction * Math.min(routeLength, age * cursorRate),
    };
  }

  function stepFoot(travelled, phaseOffset) {
    const stride = halfCycle * 2;
    const phaseDistance = travelled + phaseOffset;
    const strideIndex = Math.floor(phaseDistance / stride);
    const remaining = phaseDistance - strideIndex * stride;
    const plant = strideIndex * stride - phaseOffset + halfCycle * 0.65;
    const stanceLength = stride * 0.56;
    if (remaining <= stanceLength) {
      return { distance: plant, lift: 0 };
    }

    // A stance foot remains at the same world-space contact while the hip
    // advances. Only a swinging foot changes its ground contact location.
    const swing = (remaining - stanceLength) / (stride - stanceLength);
    return {
      distance: plant + stride * smooth(swing),
      lift: 10.5 * Math.sin(Math.PI * swing) ** 2,
    };
  }

  function knee(hip, ankle, front) {
    const upperLength = 18;
    const lowerLength = 19;
    const vx = ankle.x - hip.x;
    const vy = ankle.y - hip.y;
    const distance = Math.max(1, Math.hypot(vx, vy));
    const permitted = Math.min(upperLength + lowerLength - 0.05, distance);
    const adjacent = (upperLength ** 2 - lowerLength ** 2 + permitted ** 2) / (2 * permitted);
    const rise = Math.sqrt(Math.max(0, upperLength ** 2 - adjacent ** 2));

    return {
      x: hip.x + adjacent * vx / distance + front * vy * rise / distance,
      y: hip.y + adjacent * vy / distance - front * vx * rise / distance,
    };
  }

  function drawLeg(name, foot, hip, gait, bodyPosition, facing) {
    const footDistance = Math.max(0, Math.min(routeLength, foot.distance));
    const ground = pointAt(gait.origin + gait.direction * footDistance);
    // Work in local facing-right coordinates. The torso, clothes and two
    // independently solved leg poses then share a single body transform.
    const x = (ground.x - bodyPosition.x) * gait.direction;
    const y = ground.y - foot.lift - bodyPosition.y;
    const angle = ground.slope * gait.direction;
    const ankle = { x: x - 5 * Math.sin(angle * TAU / 360), y: y - 5 };
    const joint = knee(hip, ankle, facing);
    const seam = [
      'M', fixed(hip.x), fixed(hip.y),
      'L', fixed(joint.x), fixed(joint.y),
      'L', fixed(ankle.x), fixed(ankle.y),
    ].join(' ');

    attr(name + '-thigh', 'd', seam);
    attr(name + '-trouser', 'd', seam);
    attr(name + '-shoe', 'transform', [
      'translate(' + fixed(x) + ' ' + fixed(y) + ')',
      'rotate(' + fixed(angle) + ')',
    ].join(' '));
  }

  function drawSurveyor(gait) {
    const centre = pointAt(gait.origin + gait.direction * gait.travelled);
    const near = stepFoot(gait.travelled, 0);
    const far = stepFoot(gait.travelled, halfCycle);
    const stridePhase = gait.travelled / (2 * halfCycle) * TAU;
    const moving = smooth(gait.travelled / 14) * smooth((routeLength - gait.travelled) / 14);
    const bob = Math.cos(stridePhase * 2) * 1.75 * moving;

    // A brief turn is represented by rotation through a front-on pose. Use a
    // finite width at its narrowest point so the figure remains legible.
    const facing = gait.turn < 0 ? -1 : 1;
    const turnWidth = facing * (0.42 + 0.58 * Math.abs(gait.turn));
    attr('surveyor', 'transform', [
      'translate(' + fixed(centre.x) + ' ' + fixed(centre.y) + ')',
      'scale(' + fixed(gait.direction * turnWidth) + ' 1)',
    ].join(' '));

    translate('surveyor-body', 0, bob);
    drawLeg('near', near, { x: 0, y: -34 + bob }, gait, centre, 1);
    drawLeg('far', far, { x: -2, y: -33 + bob }, gait, centre, 1);
    rotate('surveyor-arm', Math.sin(stridePhase) * 12 * moving, 8, -58);
  }

  function drawWater(t) {
    translate('ripples-near', Math.sin(t * 0.91) * 13, Math.sin(t * 0.64) * 1.1);
    translate('ripples-far', Math.sin(t * 0.56 + 1.5) * 8, Math.sin(t * 0.81) * 0.6);
  }

  function drawComparison(api, t) {
    // Both marks are anchored to the same baseline. The dashed alternate
    // contour appears with the hollow mark. The reservoir, dam and hut never
    // shake or change their position when the estimate is introduced.
    const opacity = stepNumber < 2 ? 0 : previousStep !== 1 ? 1 : smooth(elapsed(api, t) / 0.42);
    reveal('calculated-marker', opacity);
    reveal('calculated-ridge', opacity);
  }

  return {
    setup(api) {
      const names = [
        'surveyor', 'surveyor-body', 'surveyor-arm', 'near-thigh', 'far-thigh',
        'near-trouser', 'far-trouser', 'near-shoe', 'far-shoe', 'survey-cursor',
        'ripples-near', 'ripples-far', 'calculated-marker', 'calculated-ridge',
      ];
      names.forEach(name => part(api.slide, name));
      reveal('calculated-marker', 0);
      reveal('calculated-ridge', 0);
      stepNumber = 1;
      stepWasSet = false;
      previousStep = 0;
      returningFirst = false;
    },

    step(n) {
      if (!stepWasSet) {
        returningFirst = n >= 3;
        stepWasSet = true;
      }
      if (stepNumber !== n) {
        previousStep = stepNumber;
        stepNumber = n;
      }
      if (stepNumber < 2) {
        reveal('calculated-marker', 0);
        reveal('calculated-ridge', 0);
      }
    },

    draw(api, t) {
      if (parts.size === 0) {
        return;
      }
      const gait = route(t);
      const cursorOffset = Math.max(start, Math.min(end + 45, gait.cursor + 35));
      const cursor = pointAt(cursorOffset);
      translate('survey-cursor', cursor.x, cursor.y - 1);
      drawSurveyor(gait);
      drawWater(t);
      drawComparison(api, t);
    },

    dispose() {
      parts.clear();
      stepNumber = 1;
      stepWasSet = false;
      previousStep = 0;
      returningFirst = false;
    },
  };

})());

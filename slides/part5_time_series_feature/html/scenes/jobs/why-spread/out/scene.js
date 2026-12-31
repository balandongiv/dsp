Scene.register('why-spread', (() => {
  const slideId = 'why-spread';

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

  // The paper is a schematic representation of the observation window. Its speed is
  // set in slide pixels, independently of the reported recording duration and SD.
  const pulseSeconds = 1.34;
  const tracePitch = 128;
  const firstPeak = 776;
  const traceLeft = 718;
  const traceRight = 1704;
  const writeHead = 1672;
  const scanLeft = 736;
  const scanRight = 1658;
  const scanPixelsPerSecond = 151;
  const intervalNames = Array.from({ length: 8 }, (_, index) => 'interval-' + index);
  const cableStart = 419;
  const cableEnd = 631;
  const penPivot = { x: 1764, y: 648 };

  let previousStep = 0;

  // A raised-cosine contraction has zero velocity at its start and finish. Each
  // chamber group has its own phase and a longer release than squeeze.
  function contraction(phase, onset, squeeze, release) {
    const age = phase - onset;
    if (age < 0 || age >= squeeze + release) {
      return 0;
    }
    if (age <= squeeze) {
      return (1 - Math.cos(Math.PI * age / squeeze)) / 2;
    }
    return (1 + Math.cos(Math.PI * (age - squeeze) / release)) / 2;
  }

  function around(name, x, y, sx, sy) {
    const transform = [
      'translate(' + x + ' ' + y + ')',
      'scale(' + fixed(sx) + ' ' + fixed(sy) + ')',
      'translate(' + -x + ' ' + -y + ')',
    ].join(' ');
    attr(name, 'transform', transform);
  }

  function drawHeart(phase) {
    const atrial = contraction(phase, 0.01, 0.085, 0.16);
    const ventricular = contraction(phase, 0.17, 0.135, 0.28);

    // The upper attachments stay put. The atria tuck inward first. Then the
    // ventricular mass shortens toward the base, carrying its surface vessels.
    around('atria', 179, 478, 1 - 0.055 * atrial, 1 - 0.09 * atrial);
    around('ventricles', 217, 515, 1 - 0.051 * ventricular, 1 - 0.086 * ventricular);

    // The cable follows its contact on the moving ventricular surface, while the
    // strain-relief collar remains anchored at the recorder. Both strokes follow
    // the same path so the blue insulation never separates from its outline.
    const x = 217 + (cableStart - 217) * (1 - 0.051 * ventricular);
    const y = 515 + (581 - 515) * (1 - 0.086 * ventricular);
    translate('lead-contact', x - cableStart, y - 581);
    const cable = [
      'M', fixed(x), fixed(y),
      'C', fixed(x + 110), fixed(y - 4), '483 689 588 695',
      'L', cableEnd, 695,
    ].join(' ');
    attr('cable', 'd', cable);
    attr('cable-core', 'd', cable);
  }

  // The mock chart is a continuous paper strip travelling from the take-up
  // roller at the right towards the left. A repeat covers the paper-well seam.
  // This waveform only supplies twelve segments to one illustrative pen cycle.
  // Every mark is identical and no timing graduations or amplitude units are drawn.
  const penTrace = [
    [0, 694], [32, 694], [40, 688], [48, 694], [52, 694],
    [59, 702], [66, 674], [73, 708], [80, 694], [88, 694],
    [96, 690], [104, 694], [128, 694],
  ];

  function traceHeight(position) {
    for (let i = 1; i < penTrace.length; i++) {
      const [rightX, rightY] = penTrace[i];
      if (position <= rightX) {
        const [leftX, leftY] = penTrace[i - 1];
        const fraction = (position - leftX) / (rightX - leftX);
        return leftY + (rightY - leftY) * fraction;
      }
    }
    return penTrace[0][1];
  }

  function drawPaper(phase, t) {
    // Contraction and pen rise share the same phase at the fixed writing point.
    // Only the section to its left has ink. The paper to its right is still blank.
    const traceOrigin = writeHead - 710 - 66 + tracePitch * 0.305;
    const offset = wrap(traceOrigin - tracePitch * phase, tracePitch) - tracePitch;
    translate('beat-trace', offset, 0);
    translate('intervals', offset, 0);
    translate('registration', -wrap(t * tracePitch / pulseSeconds, 76), 0);

    const tip = traceHeight(wrap(writeHead - 710 - offset, tracePitch));
    const angle = Math.atan2(694 - tip, penPivot.x - writeHead) * 360 / TAU;
    rotate('pen', angle, penPivot.x, penPivot.y);

    // The small paper-feed wheels turn as paper moves. Their shaft position is
    // fixed to the chassis, and the jacket on the feed drum stays under its cap.
    const rollerAngle = -(t * tracePitch / pulseSeconds / 13) * 360 / TAU;
    rotate('roller-0', rollerAngle, 686, 642);
    rotate('roller-1', rollerAngle, 1740, 642);
    const knurlTravel = wrap(t * tracePitch / pulseSeconds, 11);
    translate('knurls-0', 0, knurlTravel);
    translate('knurls-1', 0, knurlTravel);
    return offset;
  }

  function drawCursor(t) {
    // This cursor reads across paper already marked by the pen. It does not
    // restart when a sentence appears. Fade just the edges of the reset seam.
    const distance = wrap(t * scanPixelsPerSecond + 92, scanRight - scanLeft);
    const x = scanLeft + distance;
    const edge = smooth(distance / 28) * smooth((scanRight - x) / 28);
    translate('cursor', x, 0);
    reveal('cursor', edge);
    return x;
  }

  function drawBrackets(api, t, cursor, offset) {
    // Neighboring peak pairs follow the paper, so the bracket and its two ink
    // marks always agree. Brightness follows the cursor, not arbitrary beat size.
    const opacity = stepNumber < 2 ? 0 : previousStep !== 1 ? 1 : smooth(elapsed(api, t) / 0.38);
    reveal('intervals', opacity);

    for (let i = 0; i < intervalNames.length; i++) {
      const left = firstPeak + i * tracePitch + offset;
      const right = left + tracePitch;
      const midpoint = (left + right) / 2;
      const distance = Math.abs(midpoint - cursor);
      const focus = smooth(1 - distance / (tracePitch * 0.83));

      // If a complete interval does not fit on the written part of the strip,
      // hide that span. This prevents an apparent half-interval at the edges.
      const complete = left > traceLeft && right < Math.min(traceRight, writeHead);
      const strength = complete ? 0.18 + 0.82 * focus : 0;
      attr(intervalNames[i], 'opacity', fixed(strength));
      attr(intervalNames[i], 'stroke-width', fixed(2.4 + 1.6 * focus));
    }
  }

  return {
    setup(api) {
      const named = [
        'atria', 'ventricles', 'lead-contact', 'cable', 'cable-core', 'beat-trace',
        'registration', 'intervals', 'cursor', 'pen', 'roller-0', 'roller-1',
        'knurls-0', 'knurls-1', ...intervalNames,
      ];
      named.forEach(name => part(api.slide, name));
      stepNumber = 1;
      previousStep = 0;
      reveal('intervals', 0);
    },

    step(n) {
      previousStep = stepNumber === n ? previousStep : stepNumber;
      stepNumber = n;
      if (n < 2) {
        reveal('intervals', 0);
      }
    },

    draw(api, t) {
      if (parts.size === 0) {
        return;
      }
      const phase = wrap(t, pulseSeconds) / pulseSeconds;
      drawHeart(phase);
      const offset = drawPaper(phase, t);
      const cursor = drawCursor(t);
      drawBrackets(api, t, cursor, offset);
    },

    dispose() {
      parts.clear();
      stepNumber = 1;
      previousStep = 0;
    },
  };

})());

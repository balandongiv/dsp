Scene.register('motor-clipping', (function () {
  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Plot geometry (matches SVG clip rects & axes)
  const BEFORE_X0 = 202;
  const BEFORE_X1 = 786;
  const AFTER_X0 = 1214;
  const AFTER_X1 = 1798;
  const PLOT_W = 584;
  const PLOT_Y0 = 304;
  const PLOT_Y1 = 516;
  const Y_ZERO = 410;
  const Y_MAX_VAL = 40;
  const PY_PER_UNIT = (Y_ZERO - PLOT_Y0) / Y_MAX_VAL; // 2.65 px per m/s²

  // Magnifier geometry (lens center 1550, 308, r=58; zero at 333, +6 at 270)
  const MAG_CX = 1550;
  const MAG_R = 58;
  const MAG_X0 = MAG_CX - MAG_R; // 1492
  const MAG_W = MAG_R * 2;       // 116
  const MAG_Y_ZERO = 333;
  const MAG_Y_RAIL = 270;
  const MAG_RAIL_VAL = 6;
  const MAG_PY_PER_UNIT = (MAG_Y_ZERO - MAG_Y_RAIL) / MAG_RAIL_VAL; // 10.5 px per m/s²
  const MAG_SPAN_SAMPLES = 36;
  const MAG_MAX_DOTS = 24;

  // Bearing geometry & exact sample-locked kinematics
  const BEARING_CX = 960;
  const BEARING_CY = 526;
  const SAMPLE_RATE = 10000;
  const SLOW_FACTOR = 30;
  const SAMPLES_PER_SEC = SAMPLE_RATE / SLOW_FACTOR; // 333.333... samples/s
  const IMPACT_START = 50;
  const IMPACT_PERIOD = 200; // 0.6 s on screen -> 45 deg cage rotation per impact
  const CAGE_DEG_PER_SAMPLE = 45 / IMPACT_PERIOD; // 0.225 deg/sample
  const CAGE_SHAFT_RATIO = 0.42;

  // Streaming trace window & chunked min/max path settings
  const WINDOW_SAMPLES = 600; // 0.06 s across 584 px (3 impacts visible)
  const PX_PER_SAMPLE = PLOT_W / WINDOW_SAMPLES;
  const COL_W = 2; // 2 px min/max columns so no peak is ever lost
  const PIECE_W = 300; // 300 px pieces
  const COLS_PER_PIECE = PIECE_W / COL_W; // 150 columns per piece
  const FOCUS_OFFSET_SAMPLES = (AFTER_X1 - MAG_CX) / PX_PER_SAMPLE;
  const RAIL_LIMIT = 6;
  const RAIL_EPS = 5.95;

  // State
  let ready = false;
  let strongArr = null;
  let clippedArr = null;
  let N = 0;

  let statsBefore = null;
  let statsAfter = null;

  let strongPieces = [];
  let strongHiPieces = [];
  let clippedPieces = [];
  let clippedCapPieces = [];
  let numPieces = 0;

  let lastFirstPiece = -1;
  let lastLastPiece = -1;
  let lastTimeLeftStr = '';
  let lastTimeRightStr = '';

  let currentStep = 1;
  let prevStep = 1;

  // Cached DOM references
  let el = {};
  let magDots = [];
  let magDotActiveCount = 0;
  let cableBeforePath = null;
  let cableBeforeLen = 0;
  let cableAfterPath1 = null;
  let cableAfterLen1 = 0;

  function elCreate(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k in attrs) {
        node.setAttribute(k, String(attrs[k]));
      }
    }
    return node;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(x) {
    const c = clamp(x, 0, 1);
    return c * c * (3 - 2 * c);
  }

  function valToY(v) {
    const y = Y_ZERO - v * PY_PER_UNIT;
    return clamp(y, PLOT_Y0, PLOT_Y1);
  }

  function magValToY(v) {
    return MAG_Y_ZERO - v * MAG_PY_PER_UNIT;
  }

  function computeFeatures(arr) {
    let sumSq = 0;
    let sumQuad = 0;
    let peak = 0;
    const len = arr.length;
    for (let i = 0; i < len; i++) {
      const v = arr[i];
      const av = v < 0 ? -v : v;
      if (av > peak) peak = av;
      const v2 = v * v;
      sumSq += v2;
      sumQuad += v2 * v2;
    }
    const meanSq = sumSq / len;
    const rms = Math.sqrt(meanSq);
    const crest = rms > 0 ? peak / rms : 0;
    const kurtosis = meanSq > 0 ? (sumQuad / len) / (meanSq * meanSq) : 0;
    return { rms, peak, crest, kurtosis };
  }

  function buildPathPieces() {
    const totalSamples = N + WINDOW_SAMPLES;
    const totalPx = Math.ceil(totalSamples * PX_PER_SAMPLE);
    const totalCols = Math.ceil(totalPx / COL_W);
    numPieces = Math.ceil(totalCols / COLS_PER_PIECE);

    strongPieces = new Array(numPieces);
    strongHiPieces = new Array(numPieces);
    clippedPieces = new Array(numPieces);
    clippedCapPieces = new Array(numPieces);

    const yRailPos = valToY(RAIL_LIMIT).toFixed(1);
    const yRailNeg = valToY(-RAIL_LIMIT).toFixed(1);

    for (let p = 0; p < numPieces; p++) {
      const cStart = p * COLS_PER_PIECE;
      const cEnd = Math.min(totalCols, cStart + COLS_PER_PIECE);

      const sBuf = [];
      const sHiBuf = [];
      const cBuf = [];
      const cCapBuf = [];

      for (let c = cStart; c < cEnd; c++) {
        const i0 = Math.floor((c * COL_W) / PX_PER_SAMPLE);
        const i1 = Math.max(i0, Math.ceil(((c + 1) * COL_W) / PX_PER_SAMPLE) - 1);

        let sMin = Infinity;
        let sMax = -Infinity;
        let cMin = Infinity;
        let cMax = -Infinity;

        for (let i = i0; i <= i1; i++) {
          const idx = i % N;
          const sv = strongArr[idx];
          if (sv < sMin) sMin = sv;
          if (sv > sMax) sMax = sv;
          const cv = clippedArr[idx];
          if (cv < cMin) cMin = cv;
          if (cv > cMax) cMax = cv;
        }

        const x = (c * COL_W + COL_W * 0.5).toFixed(1);

        // Main Before trace
        const syTop = valToY(sMax);
        const syBot = valToY(sMin);
        if (syBot - syTop < 0.3) {
          sBuf.push('L' + x + ' ' + syTop.toFixed(1));
        } else {
          sBuf.push('L' + x + ' ' + syTop.toFixed(1) + 'L' + x + ' ' + syBot.toFixed(1));
        }

        // Before orange peak highlight (portions exceeding ±6 rail)
        if (sMax > RAIL_LIMIT + 0.2) {
          sHiBuf.push('M' + x + ' ' + syTop.toFixed(1) + 'L' + x + ' ' + yRailPos);
        }
        if (sMin < -RAIL_LIMIT - 0.2) {
          sHiBuf.push('M' + x + ' ' + yRailNeg + 'L' + x + ' ' + syBot.toFixed(1));
        }

        // Main After trace
        const cyTop = valToY(cMax);
        const cyBot = valToY(cMin);
        if (cyBot - cyTop < 0.3) {
          cBuf.push('L' + x + ' ' + cyTop.toFixed(1));
        } else {
          cBuf.push('L' + x + ' ' + cyTop.toFixed(1) + 'L' + x + ' ' + cyBot.toFixed(1));
        }

        // After orange flat-cap highlight (samples pinned at ±6 rail)
        const xL = (c * COL_W).toFixed(1);
        const xR = ((c + 1) * COL_W).toFixed(1);
        if (cMax >= RAIL_EPS) {
          cCapBuf.push('M' + xL + ' ' + yRailPos + 'L' + xR + ' ' + yRailPos);
        }
        if (cMin <= -RAIL_EPS) {
          cCapBuf.push('M' + xL + ' ' + yRailNeg + 'L' + xR + ' ' + yRailNeg);
        }
      }

      strongPieces[p] = sBuf.join('');
      strongHiPieces[p] = sHiBuf.join('');
      clippedPieces[p] = cBuf.join('');
      clippedCapPieces[p] = cCapBuf.join('');
    }
  }

  function joinTracePieces(pieces, firstP, lastP) {
    let out = '';
    for (let p = firstP; p <= lastP; p++) {
      out += pieces[p];
    }
    if (out.length > 0 && out[0] === 'L') {
      return 'M' + out.slice(1);
    }
    return out;
  }

  function joinOverlayPieces(pieces, firstP, lastP) {
    let out = '';
    for (let p = firstP; p <= lastP; p++) {
      out += pieces[p];
    }
    return out;
  }

  function buildGrid(container, x0) {
    if (!container) return null;
    while (container.firstChild) container.removeChild(container.firstChild);
    const mover = elCreate('g');
    const stepPx = IMPACT_PERIOD * PX_PER_SAMPLE;
    for (let k = 0; k <= 4; k++) {
      const gx = (x0 + k * stepPx).toFixed(1);
      mover.appendChild(elCreate('line', {
        x1: gx,
        y1: PLOT_Y0,
        x2: gx,
        y2: PLOT_Y1,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '1.6',
        'stroke-dasharray': '5 6'
      }));
    }
    container.appendChild(mover);
    return mover;
  }

  function buildXTicks(container, x0, x1) {
    if (!container) return { left: null, right: null };
    while (container.firstChild) container.removeChild(container.firstChild);

    container.appendChild(elCreate('line', {
      x1: x0, y1: PLOT_Y1, x2: x0, y2: PLOT_Y1 + 10,
      stroke: 'var(--sk-navy)', 'stroke-width': '2.5'
    }));
    container.appendChild(elCreate('line', {
      x1: x1, y1: PLOT_Y1, x2: x1, y2: PLOT_Y1 + 10,
      stroke: 'var(--sk-navy)', 'stroke-width': '2.5'
    }));

    const leftText = elCreate('text', {
      x: x0,
      y: 564,
      'font-family': 'inherit',
      'font-weight': '650',
      'font-size': '40',
      fill: 'var(--sk-navy)',
      'text-anchor': 'start'
    });
    leftText.textContent = '0.00';

    const rightText = elCreate('text', {
      x: x1,
      y: 564,
      'font-family': 'inherit',
      'font-weight': '650',
      'font-size': '40',
      fill: 'var(--sk-navy)',
      'text-anchor': 'end'
    });
    rightText.textContent = '0.00';

    container.appendChild(leftText);
    container.appendChild(rightText);
    return { left: leftText, right: rightText };
  }

  function buildMagDots(container) {
    magDots = [];
    magDotActiveCount = 0;
    if (!container) return;
    while (container.firstChild) container.removeChild(container.firstChild);
    for (let i = 0; i < MAG_MAX_DOTS; i++) {
      const dot = elCreate('circle', {
        cx: MAG_CX,
        cy: MAG_Y_RAIL,
        r: '4.2',
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '1.6',
        opacity: '0'
      });
      container.appendChild(dot);
      magDots.push(dot);
    }
  }

  function updateMagnifier(sEff, magAlpha) {
    if (!el.magTrace) return;
    if (magAlpha <= 0.01) return;

    const sFocus = sEff - FOCUS_OFFSET_SAMPLES;
    const halfSpan = MAG_SPAN_SAMPLES * 0.5;
    const sStart = sFocus - halfSpan;
    const sEnd = sFocus + halfSpan;
    const pxPerSamp = MAG_W / MAG_SPAN_SAMPLES;

    const iStart = Math.max(0, Math.floor(sStart));
    const iEnd = Math.min(Math.floor(sEff), Math.ceil(sEnd));

    let d = '';
    let dotIdx = 0;
    let hasClippedInLens = false;

    for (let i = iStart; i <= iEnd; i++) {
      const v = clippedArr[i % N];
      const x = MAG_X0 + (i - sStart) * pxPerSamp;
      const y = magValToY(v);
      d += (d.length === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1);

      if (v >= RAIL_EPS && x >= MAG_X0 + 2 && x <= MAG_X0 + MAG_W - 2) {
        hasClippedInLens = true;
        if (dotIdx < MAG_MAX_DOTS) {
          const dot = magDots[dotIdx];
          dot.setAttribute('cx', x.toFixed(1));
          if (dotIdx >= magDotActiveCount) {
            dot.setAttribute('opacity', '1');
          }
          dotIdx++;
        }
      }
    }

    for (let k = dotIdx; k < magDotActiveCount; k++) {
      magDots[k].setAttribute('opacity', '0');
    }
    magDotActiveCount = dotIdx;

    el.magTrace.setAttribute('d', d);

    if (el.focusRing) {
      const ringScale = hasClippedInLens ? 1.07 : 1.0;
      el.focusRing.setAttribute(
        'transform',
        'translate(1550 396) scale(' + ringScale.toFixed(3) + ')'
      );
    }
  }

  function updatePulses(s) {
    if (s < IMPACT_START) {
      if (el.impactPulse) el.impactPulse.setAttribute('opacity', '0');
      if (el.pulseBefore) el.pulseBefore.setAttribute('opacity', '0');
      if (el.pulseAfter) el.pulseAfter.setAttribute('opacity', '0');
      return;
    }

    const sinceSamples = (s - IMPACT_START) % IMPACT_PERIOD;
    const dtImpact = sinceSamples / SAMPLES_PER_SEC;

    // 1. Bearing 6-o'clock notch shockwave pulse
    const impactDur = 0.24;
    if (el.impactPulse) {
      if (dtImpact < impactDur) {
        const u = dtImpact / impactDur;
        const op = Math.sin(Math.min(1, u * 4) * Math.PI * 0.5) * (1 - u);
        const sc = 0.85 + 0.55 * u;
        el.impactPulse.setAttribute('opacity', op.toFixed(2));
        el.impactPulse.setAttribute(
          'transform',
          'translate(960 638) scale(' + sc.toFixed(3) + ')'
        );
      } else {
        el.impactPulse.setAttribute('opacity', '0');
      }
    }

    // 2. Synchronized cable pulses from sensor to both recorders
    const cableDur = 0.30;
    if (dtImpact < cableDur) {
      const u = dtImpact / cableDur;
      const fadeIn = clamp(u / 0.1, 0, 1);
      const fadeOut = clamp((1 - u) / 0.14, 0, 1);
      const op = (fadeIn * fadeOut).toFixed(2);

      // Left cable (unclipped full pulse)
      if (el.pulseBefore && cableBeforePath && cableBeforeLen > 0) {
        const pt = cableBeforePath.getPointAtLength(u * cableBeforeLen);
        el.pulseBefore.setAttribute('cx', pt.x.toFixed(1));
        el.pulseBefore.setAttribute('cy', pt.y.toFixed(1));
        el.pulseBefore.setAttribute('opacity', op);
      }

      // Right cable (passes through limiter at x=1046..1106 and shrinks)
      if (el.pulseAfter && cableAfterPath1 && cableAfterLen1 > 0) {
        let ax, ay, ar;
        if (u < 0.45) {
          const u1 = u / 0.45;
          const pt = cableAfterPath1.getPointAtLength(u1 * cableAfterLen1);
          ax = pt.x;
          ay = pt.y;
          ar = 9;
        } else if (u < 0.62) {
          const u2 = (u - 0.45) / 0.17;
          ax = 1046 + u2 * 60;
          ay = 357;
          ar = 9 - 4.5 * smoothstep(u2);
        } else {
          const u3 = (u - 0.62) / 0.38;
          ax = 1106 + u3 * 90;
          ay = 357;
          ar = 4.5;
        }
        el.pulseAfter.setAttribute('cx', ax.toFixed(1));
        el.pulseAfter.setAttribute('cy', ay.toFixed(1));
        el.pulseAfter.setAttribute('r', ar.toFixed(1));
        el.pulseAfter.setAttribute('opacity', op);
      }
    } else {
      if (el.pulseBefore) el.pulseBefore.setAttribute('opacity', '0');
      if (el.pulseAfter) el.pulseAfter.setAttribute('opacity', '0');
    }
  }

  return {
    setup(api) {
      const slide = api.slide;
      const q = function (id) { return slide.querySelector('#' + id); };

      el = {
        pulseBefore: q('motor-clipping-pulse-before'),
        pulseAfter: q('motor-clipping-pulse-after'),
        cableBefore: q('motor-clipping-cable-before'),
        cableAfter: q('motor-clipping-cable-after'),
        limiter: q('motor-clipping-limiter'),
        gridBefore: q('motor-clipping-grid-before'),
        traceBefore: q('motor-clipping-trace-before'),
        traceBeforeHi: q('motor-clipping-trace-before-hi'),
        penBefore: q('motor-clipping-pen-before'),
        xticksBefore: q('motor-clipping-xticks-before'),
        gridAfter: q('motor-clipping-grid-after'),
        railPos: q('motor-clipping-rail-pos'),
        railNeg: q('motor-clipping-rail-neg'),
        traceAfter: q('motor-clipping-trace-after'),
        traceAfterCaps: q('motor-clipping-trace-after-caps'),
        focusRing: q('motor-clipping-focus-ring'),
        penAfter: q('motor-clipping-pen-after'),
        xticksAfter: q('motor-clipping-xticks-after'),
        magnifier: q('motor-clipping-magnifier'),
        magTrace: q('motor-clipping-mag-trace'),
        magDotsWrap: q('motor-clipping-mag-dots'),
        impactPulse: q('motor-clipping-impact-pulse'),
        cageAssembly: q('motor-clipping-cage-assembly'),
        rotor: q('motor-clipping-rotor')
      };

      // Cache pen carriage parts so the vertical guide rod stays fixed
      if (el.penBefore) {
        el.penBeforePoly = el.penBefore.querySelector('polygon');
        el.penBeforeDot = el.penBefore.querySelector('circle');
      }
      if (el.penAfter) {
        el.penAfterPoly = el.penAfter.querySelector('polygon');
        el.penAfterDot = el.penAfter.querySelector('circle');
      }

      // Cache cable paths for exact pulse tracking
      if (el.cableBefore) {
        cableBeforePath = el.cableBefore.querySelector('path');
        cableBeforeLen = cableBeforePath ? cableBeforePath.getTotalLength() : 0;
      }
      if (el.cableAfter) {
        cableAfterPath1 = el.cableAfter.querySelector('path');
        cableAfterLen1 = cableAfterPath1 ? cableAfterPath1.getTotalLength() : 0;
      }

      // Build repeated static/scrolling parts
      el.gridBeforeMover = buildGrid(el.gridBefore, BEFORE_X0);
      el.gridAfterMover = buildGrid(el.gridAfter, AFTER_X0);
      el.xLabelsBefore = buildXTicks(el.xticksBefore, BEFORE_X0, BEFORE_X1);
      el.xLabelsAfter = buildXTicks(el.xticksAfter, AFTER_X0, AFTER_X1);
      buildMagDots(el.magDotsWrap);

      // Reset dynamic state
      lastFirstPiece = -1;
      lastLastPiece = -1;
      lastTimeLeftStr = '';
      lastTimeRightStr = '';
      currentStep = 1;
      prevStep = 1;

      if (typeof Signals === 'undefined' || !Signals.strong || !Signals.clipped) {
        ready = false;
        return;
      }

      strongArr = Signals.strong;
      clippedArr = Signals.clipped;
      N = Math.min(strongArr.length, clippedArr.length);
      if (N < 1) {
        ready = false;
        return;
      }

      // Compute full-record features once in setup
      statsBefore = computeFeatures(strongArr);
      statsAfter = computeFeatures(clippedArr);

      // Pre-build 2 px min/max path pieces once in setup
      buildPathPieces();
      ready = true;
    },

    step(n, api) {
      prevStep = currentStep;
      currentStep = n < 1 ? 1 : n;
    },

    draw(api, t, dt) {
      const timeSec = t >= 0 ? t : 0;
      const s = timeSec * SAMPLES_PER_SEC;

      // Bearing kinematics in exact sample lockstep:
      // At s = 50, cageAngle = 22.5 deg -> ball-1 (at 67.5 deg) hits the 90 deg notch.
      const cageDeg = (22.5 + (s - IMPACT_START) * CAGE_DEG_PER_SAMPLE) % 360;
      const shaftDeg = ((22.5 + (s - IMPACT_START) * CAGE_DEG_PER_SAMPLE) / CAGE_SHAFT_RATIO) % 360;

      if (el.cageAssembly) {
        el.cageAssembly.setAttribute(
          'transform',
          'rotate(' + cageDeg.toFixed(2) + ' ' + BEARING_CX + ' ' + BEARING_CY + ')'
        );
      }
      if (el.rotor) {
        el.rotor.setAttribute(
          'transform',
          'rotate(' + shaftDeg.toFixed(2) + ' ' + BEARING_CX + ' ' + BEARING_CY + ')'
        );
      }

      updatePulses(s);

      if (!ready) return;

      // Step-driven visual focus (smooth transitions, no jump)
      const stepAge = Math.max(0, timeSec - (api.stepStarted || 0));
      const trans = smoothstep(stepAge / 0.45);

      let beforeHiOp, railOp, capsOp, magOp;
      if (currentStep === 1) {
        if (prevStep >= 2) {
          beforeHiOp = trans;
          railOp = 1 - 0.75 * trans;
          capsOp = 1 - trans;
          magOp = 1 - trans;
        } else {
          beforeHiOp = 1;
          railOp = 0.25;
          capsOp = 0;
          magOp = 0;
        }
      } else if (currentStep === 2) {
        if (prevStep === 1) {
          beforeHiOp = 1 - trans;
          railOp = 0.25 + 0.75 * trans;
          capsOp = trans;
          magOp = trans;
        } else {
          beforeHiOp = 0;
          railOp = 1;
          capsOp = 1;
          magOp = 1;
        }
      } else {
        // Step 3+: paired traces continue in synchrony with rail & magnifier active
        if (prevStep === 1) {
          beforeHiOp = 1 - trans;
          railOp = 0.25 + 0.75 * trans;
          capsOp = trans;
          magOp = trans;
        } else {
          beforeHiOp = 0;
          railOp = 1;
          capsOp = 1;
          magOp = 1;
        }
      }

      if (el.traceBeforeHi) el.traceBeforeHi.setAttribute('opacity', beforeHiOp.toFixed(2));
      if (el.railPos) el.railPos.setAttribute('opacity', railOp.toFixed(2));
      if (el.railNeg) el.railNeg.setAttribute('opacity', railOp.toFixed(2));
      if (el.traceAfterCaps) el.traceAfterCaps.setAttribute('opacity', capsOp.toFixed(2));
      if (el.focusRing) el.focusRing.setAttribute('opacity', magOp.toFixed(2));
      if (el.magnifier) el.magnifier.setAttribute('opacity', magOp.toFixed(2));

      // Seamless sample coordinate for scrolling traces:
      // Fills from right edge for s < WINDOW_SAMPLES, then loops seamlessly over N samples.
      const sEff = s < WINDOW_SAMPLES
        ? s
        : WINDOW_SAMPLES + ((s - WINDOW_SAMPLES) % N);

      // Determine visible piece window (visible 584 px + 300 px buffer)
      const xHead = sEff * PX_PER_SAMPLE;
      const xLeft = Math.max(0, xHead - PLOT_W - PIECE_W * 0.5);
      const xRight = xHead + PIECE_W * 0.5;
      const firstPiece = clamp(Math.floor(xLeft / PIECE_W), 0, numPieces - 1);
      const lastPiece = clamp(Math.floor(xRight / PIECE_W), 0, numPieces - 1);

      if (firstPiece !== lastFirstPiece || lastPiece !== lastLastPiece) {
        if (el.traceBefore) {
          el.traceBefore.setAttribute('d', joinTracePieces(strongPieces, firstPiece, lastPiece));
        }
        if (el.traceBeforeHi) {
          el.traceBeforeHi.setAttribute('d', joinOverlayPieces(strongHiPieces, firstPiece, lastPiece));
        }
        if (el.traceAfter) {
          el.traceAfter.setAttribute('d', joinTracePieces(clippedPieces, firstPiece, lastPiece));
        }
        if (el.traceAfterCaps) {
          el.traceAfterCaps.setAttribute('d', joinOverlayPieces(clippedCapPieces, firstPiece, lastPiece));
        }
        lastFirstPiece = firstPiece;
        lastLastPiece = lastPiece;
      }

      // Smoothly translate prepared trace paths inside their clipPaths
      const txBefore = (BEFORE_X1 - xHead).toFixed(2);
      const txAfter = (AFTER_X1 - xHead).toFixed(2);
      const tfBefore = 'translate(' + txBefore + ' 0)';
      const tfAfter = 'translate(' + txAfter + ' 0)';

      if (el.traceBefore) el.traceBefore.setAttribute('transform', tfBefore);
      if (el.traceBeforeHi) el.traceBeforeHi.setAttribute('transform', tfBefore);
      if (el.traceAfter) el.traceAfter.setAttribute('transform', tfAfter);
      if (el.traceAfterCaps) el.traceAfterCaps.setAttribute('transform', tfAfter);

      // Scroll vertical 0.02 s grid lines in exact sample lockstep
      const gridShift = -((sEff % IMPACT_PERIOD) * PX_PER_SAMPLE);
      const tfGrid = 'translate(' + gridShift.toFixed(2) + ' 0)';
      if (el.gridBeforeMover) el.gridBeforeMover.setAttribute('transform', tfGrid);
      if (el.gridAfterMover) el.gridAfterMover.setAttribute('transform', tfGrid);

      // Update pen tip positions at the right edge of each recorder
      const idxNow = Math.floor(sEff) % N;
      const dyBefore = valToY(strongArr[idxNow]) - Y_ZERO;
      const dyAfter = valToY(clippedArr[idxNow]) - Y_ZERO;

      if (el.penBeforePoly) {
        el.penBeforePoly.setAttribute('transform', 'translate(0 ' + dyBefore.toFixed(1) + ')');
      }
      if (el.penBeforeDot) {
        el.penBeforeDot.setAttribute('cy', dyBefore.toFixed(1));
      }
      if (el.penAfterPoly) {
        el.penAfterPoly.setAttribute('transform', 'translate(0 ' + dyAfter.toFixed(1) + ')');
      }
      if (el.penAfterDot) {
        el.penAfterDot.setAttribute('cy', dyAfter.toFixed(1));
      }

      // Update live time axis labels (0.00 to 1.00 s) only when text changes
      const tRight = (s % N) / SAMPLE_RATE;
      const tLeft = Math.max(0, tRight - WINDOW_SAMPLES / SAMPLE_RATE);
      const strLeft = tLeft.toFixed(2);
      const strRight = tRight.toFixed(2);

      if (strLeft !== lastTimeLeftStr) {
        if (el.xLabelsBefore && el.xLabelsBefore.left) el.xLabelsBefore.left.textContent = strLeft;
        if (el.xLabelsAfter && el.xLabelsAfter.left) el.xLabelsAfter.left.textContent = strLeft;
        lastTimeLeftStr = strLeft;
      }
      if (strRight !== lastTimeRightStr) {
        if (el.xLabelsBefore && el.xLabelsBefore.right) el.xLabelsBefore.right.textContent = strRight;
        if (el.xLabelsAfter && el.xLabelsAfter.right) el.xLabelsAfter.right.textContent = strRight;
        lastTimeRightStr = strRight;
      }

      // Update magnified view of the flat clipped tip at the +6 rail
      updateMagnifier(sEff, magOp);
    },

    dispose() {
      const clearNode = function (node) {
        if (!node) return;
        while (node.firstChild) node.removeChild(node.firstChild);
      };
      clearNode(el.gridBefore);
      clearNode(el.gridAfter);
      clearNode(el.xticksBefore);
      clearNode(el.xticksAfter);
      clearNode(el.magDotsWrap);

      el = {};
      magDots = [];
      magDotActiveCount = 0;
      strongPieces = [];
      strongHiPieces = [];
      clippedPieces = [];
      clippedCapPieces = [];
      strongArr = null;
      clippedArr = null;
      statsBefore = null;
      statsAfter = null;
      cableBeforePath = null;
      cableAfterPath1 = null;
      ready = false;
      lastFirstPiece = -1;
      lastLastPiece = -1;
    }
  };
})());

(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Geometry constants matching scene.svg.js exactly
  const CENTER_X = 960;
  const TRACE_LEFT = 42;
  const TRACE_RIGHT = 1860;
  const PEN_X = 1854;
  const RAW_BASE_Y = 486;
  const SUM_BASE_Y = 604;
  const SUM_TOP_CLIP = 518;
  const TRACE_TOP_CLIP = 384;
  const TRACE_BOT_CLIP = 498;

  // Exact Tukey pulse matching ART path coordinates to 0.05 px
  const PULSE_HALF_W = 55;
  const PULSE_FLAT_HALF = 19.25;
  const PULSE_TAPER = PULSE_HALF_W - PULSE_FLAT_HALF; // 35.75
  const PULSE_AMP = 88; // 486 - 398
  const PULSE_AREA = 2 * PULSE_FLAT_HALF + PULSE_TAPER; // 74.25
  const PULSE_KNOTS = [
    -55, -50, -45, -40, -35, -30, -25, -19.25,
    19.25, 25, 30, 35, 40, 45, 50, 55
  ];

  // Repeating chart-paper geometry (exact integer divisor of LAP_PX)
  const GRID_STEP = 60;
  const HOLE_STEP = 60;
  const LAP_PX = 1980; // 33 * 60 => seamless grid & hole wrap
  const ROLLER_CX = 24;
  const ROLLER_R = 18;

  // Shutter window bounds (outer edges stay inside 108..1812 and bumpers 66..1854)
  const HALF_W_NARROW = 55; // W = 110 px ([905, 1015])
  const HALF_W_WIDE = 460;  // W = 920 px ([500, 1420])
  const CALIPER_LIFT_DY = -76;

  // Cycle timing (seconds)
  const CYCLE_STEP1 = 10.0;
  const STEP1_HOLD_START = 0.8;
  const STEP1_HOLD_END = 5.6;
  const STEP1_MOVE_DUR = CYCLE_STEP1 - (STEP1_HOLD_END - STEP1_HOLD_START); // 5.2 s

  const CYCLE_STEP2 = 10.0;
  const STEP2_VWIDE = 160; // px/s inside wide window (unobstructed 1360 -> 1008)
  const STEP2_T1 = 0.5;
  const STEP2_T2 = 3.3;
  const STEP2_T3 = 3.8;
  const STEP2_T4 = 6.0;
  const STEP2_T5 = 6.6;
  const STEP2_VCRUISE = (1580 - 0.25 * STEP2_VWIDE) / 3.3; // 466.6667 px/s

  const BLEND_DUR = 0.55;

  // Cached DOM references and animation state
  let els = null;
  let rollerRibs = [];
  let currentStep = 1;
  let localStepStarted = 0;
  let hasDrawn = false;
  let lastT = -Infinity;
  let lastState = null;
  let blendFrom = null;
  let lastPulseClipState = '';

  function fmt(n) {
    return (Math.round(n * 100) / 100).toString();
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(x) {
    const c = clamp(x, 0, 1);
    return c * c * (3 - 2 * c);
  }

  function easeInOutSine(p) {
    return 0.5 - 0.5 * Math.cos(Math.PI * clamp(p, 0, 1));
  }

  function makeEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], attrs[keys[i]]);
      }
    }
    return node;
  }

  function clearNode(node) {
    if (!node) return;
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  // Exact Tukey pulse height [0..1] at offset dx from pulse center
  function pulseValue(dx) {
    const adx = Math.abs(dx);
    if (adx >= PULSE_HALF_W) return 0;
    if (adx <= PULSE_FLAT_HALF) return 1;
    const u = (PULSE_HALF_W - adx) / PULSE_TAPER;
    return 0.5 * (1 - Math.cos(Math.PI * u));
  }

  // Exact antiderivative of pulseValue from -inf to x
  function pulseCDF(x) {
    if (x <= -PULSE_HALF_W) return 0;
    if (x >= PULSE_HALF_W) return PULSE_AREA;
    if (x < -PULSE_FLAT_HALF) {
      const s = x + PULSE_HALF_W;
      return 0.5 * s - (PULSE_TAPER / (2 * Math.PI)) * Math.sin((Math.PI * s) / PULSE_TAPER);
    }
    if (x <= PULSE_FLAT_HALF) {
      return 0.5 * PULSE_TAPER + (x + PULSE_FLAT_HALF);
    }
    const r = PULSE_HALF_W - x;
    return PULSE_AREA - (0.5 * r - (PULSE_TAPER / (2 * Math.PI)) * Math.sin((Math.PI * r) / PULSE_TAPER));
  }

  // Map raw unwrapped scroll distance to visible pulse center in [-30, 1950)
  function scrollToPulseX(scrollPx) {
    let phase = scrollPx % LAP_PX;
    if (phase < 0) phase += LAP_PX;
    let px = CENTER_X - phase;
    if (px < -30) px += LAP_PX;
    return px;
  }

  function shortestPulseDelta(a, b) {
    let d = a - b;
    while (d > LAP_PX * 0.5) d -= LAP_PX;
    while (d < -LAP_PX * 0.5) d += LAP_PX;
    return d;
  }

  // Monotonic C1 scroll schedule for Step 1 (pulse visible at t=0 near 1073 px, holds at 960 for 4.8 s)
  function step1Scroll(u) {
    const cycle = Math.floor(u / CYCLE_STEP1);
    const s = u - cycle * CYCLE_STEP1;
    let within;
    if (s < STEP1_HOLD_START) {
      const p = (STEP1_MOVE_DUR - STEP1_HOLD_START + s) / STEP1_MOVE_DUR;
      within = LAP_PX * (easeInOutSine(p) - 1);
    } else if (s < STEP1_HOLD_END) {
      within = 0;
    } else {
      const p = (s - STEP1_HOLD_END) / STEP1_MOVE_DUR;
      within = LAP_PX * easeInOutSine(p);
    }
    return cycle * LAP_PX + within;
  }

  // Monotonic C1 scroll schedule for Step 2 (runs cleanly across wide window, holds matched at 960)
  function step2Scroll(u) {
    const cycle = Math.floor(u / CYCLE_STEP2);
    const s = u - cycle * CYCLE_STEP2;
    let within;
    if (s < STEP2_T1) {
      within = 0.5 * STEP2_VCRUISE * (s - (STEP2_T1 / Math.PI) * Math.sin((Math.PI * s) / STEP2_T1));
    } else if (s < STEP2_T2) {
      within = 0.25 * STEP2_VCRUISE + STEP2_VCRUISE * (s - STEP2_T1);
    } else if (s < STEP2_T3) {
      const x = s - STEP2_T2;
      const dt = STEP2_T3 - STEP2_T2;
      within = 3.05 * STEP2_VCRUISE +
        0.5 * (STEP2_VCRUISE + STEP2_VWIDE) * x +
        (0.5 * (STEP2_VCRUISE - STEP2_VWIDE) * dt / Math.PI) * Math.sin((Math.PI * x) / dt);
    } else if (s < STEP2_T4) {
      within = 1580 + STEP2_VWIDE * (s - STEP2_T3);
    } else if (s < STEP2_T5) {
      const x = s - STEP2_T4;
      const dt = STEP2_T5 - STEP2_T4;
      within = 1932 + 0.5 * STEP2_VWIDE * (x + (dt / Math.PI) * Math.sin((Math.PI * x) / dt));
    } else {
      within = LAP_PX;
    }
    return cycle * LAP_PX + within;
  }

  function computeState(step, u) {
    if (step <= 1) {
      const s = ((u % CYCLE_STEP1) + CYCLE_STEP1) % CYCLE_STEP1;
      const scrollX = step1Scroll(u);
      const pulseX = scrollToPulseX(scrollX);

      // Caliper lifts smoothly to compare Event duration against shutters and holds 2.6 s
      let caliperDy = 0;
      if (s >= 1.4 && s < 2.3) {
        caliperDy = CALIPER_LIFT_DY * smoothstep((s - 1.4) / 0.9);
      } else if (s >= 2.3 && s < 4.9) {
        caliperDy = CALIPER_LIFT_DY;
      } else if (s >= 4.9 && s < 5.6) {
        caliperDy = CALIPER_LIFT_DY * (1 - smoothstep((s - 4.9) / 0.7));
      }

      // Raw replay cursor retraces pulse duration while captured in window
      let cursorAlpha = 0;
      let cursorLocalX = -PULSE_HALF_W;
      let trailSpan = 0;
      if (s >= 0.65 && s <= 5.65) {
        const fadeIn = smoothstep((s - 0.65) / 0.2);
        const fadeOut = 1 - smoothstep((s - 5.45) / 0.2);
        cursorAlpha = fadeIn * fadeOut;
        if (s < STEP1_HOLD_START) {
          cursorLocalX = -PULSE_HALF_W;
          trailSpan = 0;
        } else {
          const sweepT = s - STEP1_HOLD_START;
          cursorLocalX = -PULSE_HALF_W * Math.cos((Math.PI * sweepT) / 1.1);
          trailSpan = sweepT < 1.1 ? (cursorLocalX + PULSE_HALF_W) : 2 * PULSE_HALF_W;
        }
      }

      return {
        scrollX: scrollX,
        pulseX: pulseX,
        halfW: HALF_W_NARROW,
        caliperDy: caliperDy,
        cursorAlpha: cursorAlpha,
        cursorLocalX: cursorLocalX,
        trailSpan: trailSpan
      };
    }

    // Step 2: Shutters open wide (920 px) and close back (110 px) while trace keeps running
    const s = ((u % CYCLE_STEP2) + CYCLE_STEP2) % CYCLE_STEP2;
    const scrollX = step2Scroll(u);
    const pulseX = scrollToPulseX(scrollX);

    let halfW;
    if (s < 1.2) {
      halfW = HALF_W_NARROW + (HALF_W_WIDE - HALF_W_NARROW) * smoothstep(s / 1.2);
    } else if (s < 6.4) {
      halfW = HALF_W_WIDE;
    } else if (s < 7.4) {
      halfW = HALF_W_WIDE - (HALF_W_WIDE - HALF_W_NARROW) * smoothstep((s - 6.4) / 1.0);
    } else {
      halfW = HALF_W_NARROW;
    }

    // Cursor rides smoothly inside the active central viewing zone (clear of side labels)
    const visLeft = smoothstep((pulseX - 420) / 140);
    const visRight = smoothstep((1480 - pulseX) / 140);
    const cursorAlpha = visLeft * visRight;
    const cursorLocalX = -PULSE_HALF_W * Math.cos((Math.PI * u) / 1.15);

    return {
      scrollX: scrollX,
      pulseX: pulseX,
      halfW: halfW,
      caliperDy: 0,
      cursorAlpha: cursorAlpha,
      cursorLocalX: cursorLocalX,
      trailSpan: 2 * PULSE_HALF_W
    };
  }

  function buildStaticParts() {
    // 1. Chart-paper vertical gridlines (1 path for cheap scrolling) + gentle horizontal mid/peak guides
    clearNode(els.gridLines);
    let vd = '';
    for (let x = 0; x <= 1980 + GRID_STEP; x += GRID_STEP) {
      vd += 'M' + x + ' ' + TRACE_TOP_CLIP + 'V' + TRACE_BOT_CLIP;
    }
    els.gridLines.appendChild(makeEl('path', {
      d: vd,
      fill: 'none',
      stroke: 'var(--sk-pale-strong)',
      'stroke-width': '2'
    }));
    els.gridLines.appendChild(makeEl('line', {
      x1: '-60',
      y1: fmt(RAW_BASE_Y - PULSE_AMP * 0.5),
      x2: '2040',
      y2: fmt(RAW_BASE_Y - PULSE_AMP * 0.5),
      stroke: 'var(--sk-pale-border)',
      'stroke-width': '1.5',
      'stroke-dasharray': '6 10',
      opacity: '0.55'
    }));
    els.gridLines.appendChild(makeEl('line', {
      x1: '-60',
      y1: fmt(RAW_BASE_Y - PULSE_AMP),
      x2: '2040',
      y2: fmt(RAW_BASE_Y - PULSE_AMP),
      stroke: 'var(--sk-pale-border)',
      'stroke-width': '1.5',
      'stroke-dasharray': '6 10',
      opacity: '0.45'
    }));

    // 2. Chart recorder sprocket perforations along lower margin (below replay trail bar)
    clearNode(els.paperHoles);
    for (let x = 0; x <= 1980 + HOLE_STEP; x += HOLE_STEP) {
      els.paperHoles.appendChild(makeEl('circle', {
        cx: x,
        cy: '493.8',
        r: '1.9',
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '1.4'
      }));
    }

    // 3. Rail calibration ticks centered at x=960 in exact event-duration increments (half = 55 px)
    clearNode(els.railTicks);
    let rd = '';
    for (let k = -32; k <= 32; k++) {
      const tx = CENTER_X + k * 27.5;
      if (tx < 70 || tx > 1850) continue;
      const major = (k % 2 === 0);
      const yTop = major ? 261 : 265;
      rd += 'M' + fmt(tx) + ' ' + yTop + 'V272';
    }
    els.railTicks.appendChild(makeEl('path', {
      d: rd,
      fill: 'none',
      stroke: 'var(--sk-navy)',
      'stroke-width': '1.8',
      'stroke-linecap': 'round',
      opacity: '0.65'
    }));

    // 4. Caliper vernier scale ticks aligned to left jaw x=905 (10 divisions across 110 px)
    clearNode(els.caliperTicks);
    let cd = '';
    for (let i = 0; i <= 14; i++) {
      const tx = 905 + i * 11;
      if (tx > 1068) break;
      const major = (i % 5 === 0);
      const yTop = major ? 383 : 387;
      cd += 'M' + fmt(tx) + ' ' + yTop + 'V393';
    }
    els.caliperTicks.appendChild(makeEl('path', {
      d: cd,
      fill: 'none',
      stroke: 'var(--sk-navy)',
      'stroke-width': '1.8',
      'stroke-linecap': 'round'
    }));

    // 5. Subtle horizontal percentage guides in Summary level trough (25%, 50%, 75% of peak 88 px)
    clearNode(els.summaryTicks);
    for (let q = 1; q <= 3; q++) {
      const gy = SUM_BASE_Y - PULSE_AMP * (q * 0.25);
      if (gy < SUM_TOP_CLIP) continue;
      els.summaryTicks.appendChild(makeEl('line', {
        x1: String(TRACE_LEFT),
        y1: fmt(gy),
        x2: String(TRACE_RIGHT),
        y2: fmt(gy),
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '1.5',
        'stroke-dasharray': '6 10',
        opacity: '0.58'
      }));
    }

    // 6. Replay duration bar drawn cleanly along baseline beneath pulse stroke
    clearNode(els.replayTrail);
    els.trailBar = makeEl('rect', {
      x: '905',
      y: '486',
      width: '0',
      height: '5',
      rx: '2.5',
      fill: 'var(--sk-accent)',
      opacity: '0'
    });
    els.replayTrail.appendChild(els.trailBar);

    // 7. Cylindrical vertical seam ribs on take-up drum (remove prior ones if setup repeats)
    for (let i = 0; i < rollerRibs.length; i++) {
      if (rollerRibs[i].parentNode) {
        rollerRibs[i].parentNode.removeChild(rollerRibs[i]);
      }
    }
    rollerRibs = [];
    for (let i = 0; i < 4; i++) {
      const rib = makeEl('line', {
        x1: String(ROLLER_CX),
        y1: '384',
        x2: String(ROLLER_CX),
        y2: '498',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '2',
        opacity: '0'
      });
      els.rollerBands.appendChild(rib);
      rollerRibs.push(rib);
    }
  }

  // Collect exact clipped sample points for pulse spanning [dxMin, dxMax]
  function samplePulseSegment(dxMin, dxMax) {
    const pts = [{ dx: dxMin, y: RAW_BASE_Y - pulseValue(dxMin) * PULSE_AMP }];
    for (let i = 0; i < PULSE_KNOTS.length; i++) {
      const k = PULSE_KNOTS[i];
      if (k > dxMin + 0.01 && k < dxMax - 0.01) {
        pts.push({ dx: k, y: RAW_BASE_Y - pulseValue(k) * PULSE_AMP });
      }
    }
    pts.push({ dx: dxMax, y: RAW_BASE_Y - pulseValue(dxMax) * PULSE_AMP });
    return pts;
  }

  const attributeValues = new WeakMap();

  function setAttr(node, name, value) {
    let attributes = attributeValues.get(node);
    if (!attributes) {
      attributes = Object.create(null);
      attributeValues.set(node, attributes);
    }
    if (attributes[name] === value) return;
    attributes[name] = value;
    node.setAttribute(name, value);
  }

  function renderPulseAndTrace(pulseX) {
    const leftEdge = pulseX - PULSE_HALF_W;
    const rightEdge = pulseX + PULSE_HALF_W;

    // Completely off-paper (past take-up drum or not yet reached by stylus nib)
    if (rightEdge <= TRACE_LEFT || leftEdge >= PEN_X) {
      setAttr(els.tracePath, 'd', 'M' + TRACE_LEFT + ' ' + RAW_BASE_Y + 'L' + PEN_X + ' ' + RAW_BASE_Y);
      setAttr(els.pulseGroup, 'opacity', '0');
      lastPulseClipState = 'hidden';
      return;
    }

    const visStart = leftEdge < TRACE_LEFT ? TRACE_LEFT : leftEdge;
    const visEnd = rightEdge > PEN_X ? PEN_X : rightEdge;
    const dxMin = visStart - pulseX;
    const dxMax = visEnd - pulseX;
    const isFull = (dxMin <= -PULSE_HALF_W + 0.01 && dxMax >= PULSE_HALF_W - 0.01);

    const leftBaseline = 'M' + TRACE_LEFT + ' ' + RAW_BASE_Y + 'H' + fmt(visStart);
    const rightBaseline = 'M' + fmt(visEnd) + ' ' + RAW_BASE_Y + 'H' + PEN_X;
    setAttr(els.tracePath, 'd', leftBaseline + rightBaseline);

    // Highlighted orange pulse group
    setAttr(els.pulseGroup, 'opacity', '1');
    setAttr(els.pulseGroup, 'transform', 'translate(' + fmt(pulseX) + ' 0)');

    if (!isFull || lastPulseClipState !== 'full') {
      const pts = samplePulseSegment(dxMin, dxMax);
      let sd = '';
      for (let i = 0; i < pts.length; i++) {
        sd += (i === 0 ? 'M' : 'L') + fmt(pts[i].dx) + ' ' + fmt(pts[i].y);
      }
      const fd = 'M' + fmt(dxMin) + ' ' + RAW_BASE_Y +
        sd.replace('M', 'L') +
        'L' + fmt(dxMax) + ' ' + RAW_BASE_Y + 'Z';
      setAttr(els.pulseFill, 'd', fd);
      setAttr(els.pulseStroke, 'd', sd);
      lastPulseClipState = isFull ? 'full' : 'partial';
    }
  }

  function applyState(st) {
    const wLeft = CENTER_X - st.halfW;
    const wRight = CENTER_X + st.halfW;
    const wWidth = 2 * st.halfW;

    // 1. Chart paper scrolling grid and feed holes
    let gridShift = st.scrollX % GRID_STEP;
    if (gridShift < 0) gridShift += GRID_STEP;
    setAttr(els.gridLines, 'transform', 'translate(' + fmt(-gridShift) + ' 0)');

    let holeShift = st.scrollX % HOLE_STEP;
    if (holeShift < 0) holeShift += HOLE_STEP;
    setAttr(els.paperHoles, 'transform', 'translate(' + fmt(-holeShift) + ' 0)');

    // 2. Rotating take-up drum seam ribs (front face moves left matching paper speed)
    const theta = st.scrollX / ROLLER_R;
    for (let i = 0; i < rollerRibs.length; i++) {
      const ang = i * (Math.PI * 0.5) - theta;
      const front = Math.cos(ang);
      if (front > 0.02) {
        const rx = ROLLER_CX + ROLLER_R * Math.sin(ang);
        setAttr(rollerRibs[i], 'x1', fmt(rx));
        setAttr(rollerRibs[i], 'x2', fmt(rx));
        setAttr(rollerRibs[i], 'opacity', fmt(0.2 + 0.65 * front));
      } else {
        setAttr(rollerRibs[i], 'opacity', '0');
      }
    }

    // 3. Sliding shutters, vertical projection guides, and active window wash
    const leftT = 'translate(' + fmt(wLeft) + ' 0)';
    const rightT = 'translate(' + fmt(wRight) + ' 0)';
    setAttr(els.shutterLeft, 'transform', leftT);
    setAttr(els.shutterRight, 'transform', rightT);
    setAttr(els.guideLeft, 'transform', leftT);
    setAttr(els.guideRight, 'transform', rightT);
    setAttr(els.windowWash, 'x', fmt(wLeft));
    setAttr(els.windowWash, 'width', fmt(wWidth));

    // 4. Vernier caliper holding Event duration (lifts to shutters for comparison)
    const caliperX = st.pulseX - CENTER_X;
    const caliperOpacity = smoothstep((st.pulseX - 110) / 100) * smoothstep((1770 - st.pulseX) / 100);
    els.caliper.style.transform = 'translate(' + fmt(caliperX) + 'px, ' + fmt(st.caliperDy) + 'px)';
    setAttr(els.caliper, 'opacity', fmt(caliperOpacity));

    // 5. Raw trace path, orange pulse highlight, and stylus pen carriage tracking x=1854
    renderPulseAndTrace(st.pulseX);
    const penY = RAW_BASE_Y - pulseValue(PEN_X - st.pulseX) * PULSE_AMP;
    setAttr(els.penCarriage, 'transform', 'translate(0 ' + fmt(penY - RAW_BASE_Y) + ')');

    // 6. Exact Summary level bar = integral of pulse across [wLeft, wRight] divided by width
    const area = pulseCDF(wRight - st.pulseX) - pulseCDF(wLeft - st.pulseX);
    const mean = wWidth > 0 ? area / wWidth : 0;
    const barH = clamp(mean * PULSE_AMP, 0, PULSE_AMP);
    const barY = SUM_BASE_Y - barH;
    const barOpacity = clamp(barH / 1.5, 0, 1);

    setAttr(els.summaryBar, 'x', fmt(wLeft));
    setAttr(els.summaryBar, 'width', fmt(wWidth));
    setAttr(els.summaryBar, 'y', fmt(barY));
    setAttr(els.summaryBar, 'height', fmt(barH));
    setAttr(els.summaryBar, 'opacity', fmt(barOpacity));

    setAttr(els.summaryCap, 'x1', fmt(wLeft - 6));
    setAttr(els.summaryCap, 'x2', fmt(wRight + 6));
    setAttr(els.summaryCap, 'y1', fmt(barY));
    setAttr(els.summaryCap, 'y2', fmt(barY));
    setAttr(els.summaryCap, 'opacity', fmt(barOpacity));

    // 7. Raw replay cursor & swept baseline duration bar
    if (st.cursorAlpha > 0.01) {
      const cx = st.pulseX + st.cursorLocalX;
      const cy = RAW_BASE_Y - pulseValue(st.cursorLocalX) * PULSE_AMP;
      setAttr(els.replayCursor, 'transform', 'translate(' + fmt(cx) + ' 0)');
      setAttr(els.replayCursor, 'opacity', fmt(st.cursorAlpha));
      setAttr(els.cursorLine, 'y1', fmt(cy));
      setAttr(els.cursorDot, 'cy', fmt(cy));

      const rawStart = st.pulseX - PULSE_HALF_W;
      const rawEnd = rawStart + st.trailSpan;
      const tStart = clamp(rawStart, TRACE_LEFT, PEN_X);
      const tEnd = clamp(rawEnd, TRACE_LEFT, PEN_X);
      const tWidth = Math.max(0, tEnd - tStart);
      setAttr(els.trailBar, 'x', fmt(tStart));
      setAttr(els.trailBar, 'width', fmt(tWidth));
      setAttr(els.trailBar, 'opacity', fmt(st.cursorAlpha * (tWidth > 0.5 ? 0.92 : 0)));
    } else {
      setAttr(els.replayCursor, 'opacity', '0');
      setAttr(els.trailBar, 'opacity', '0');
    }
  }

  Scene.register('visibility-limit', {
    setup(api) {
      const root = api.slide;
      els = {
        windowWash: root.querySelector('#visibility-limit-window-wash'),
        gridLines: root.querySelector('#visibility-limit-grid-lines'),
        paperHoles: root.querySelector('#visibility-limit-paper-holes'),
        guideLeft: root.querySelector('#visibility-limit-guide-left'),
        guideRight: root.querySelector('#visibility-limit-guide-right'),
        replayTrail: root.querySelector('#visibility-limit-replay-trail'),
        tracePath: root.querySelector('#visibility-limit-trace-path'),
        pulseGroup: root.querySelector('#visibility-limit-pulse-group'),
        pulseFill: root.querySelector('#visibility-limit-pulse-fill'),
        pulseStroke: root.querySelector('#visibility-limit-pulse-stroke'),
        summaryTicks: root.querySelector('#visibility-limit-summary-ticks'),
        summaryBar: root.querySelector('#visibility-limit-summary-bar'),
        summaryCap: root.querySelector('#visibility-limit-summary-cap'),
        replayCursor: root.querySelector('#visibility-limit-replay-cursor'),
        cursorLine: root.querySelector('#visibility-limit-cursor-line'),
        cursorDot: root.querySelector('#visibility-limit-cursor-dot'),
        railTicks: root.querySelector('#visibility-limit-rail-ticks'),
        shutterLeft: root.querySelector('#visibility-limit-shutter-left'),
        shutterRight: root.querySelector('#visibility-limit-shutter-right'),
        caliper: root.querySelector('#visibility-limit-caliper'),
        caliperTicks: root.querySelector('#visibility-limit-caliper-ticks'),
        rollerBands: root.querySelector('#visibility-limit-roller-bands'),
        penCarriage: root.querySelector('#visibility-limit-pen-carriage'),
        trailBar: null
      };

      els.caliper.style.willChange = 'transform';
      currentStep = 1;
      localStepStarted = 0;
      hasDrawn = false;
      lastT = -Infinity;
      lastState = null;
      blendFrom = null;
      lastPulseClipState = '';

      buildStaticParts();
      const initial = computeState(1, 0);
      applyState(initial);
      lastState = initial;
    },

    step(n, api) {
      const nextStep = n >= 2 ? 2 : 1;
      localStepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : Math.max(0, lastT === -Infinity ? 0 : lastT);

      if (hasDrawn && lastState) {
        blendFrom = {
          halfW: lastState.halfW,
          caliperDy: lastState.caliperDy,
          pulseX: lastState.pulseX,
          cursorAlpha: lastState.cursorAlpha
        };
      } else {
        blendFrom = null;
      }

      currentStep = nextStep;
    },

    draw(api, t, dt) {
      if (!els) return;

      const stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : localStepStarted;
      const u = Math.max(0, t - stepStarted);
      const isScrubBack = t < lastT - 1e-4;
      if (isScrubBack) {
        blendFrom = null;
      }

      const target = computeState(currentStep, u);
      let st = target;

      if (blendFrom && u < BLEND_DUR) {
        const k = smoothstep(u / BLEND_DUR);
        const startTarget = computeState(currentStep, 0);
        const pulseOff = shortestPulseDelta(startTarget.pulseX, blendFrom.pulseX) * (1 - k);
        st = {
          scrollX: target.scrollX + pulseOff,
          pulseX: scrollToPulseX(target.scrollX + pulseOff),
          halfW: blendFrom.halfW + (target.halfW - blendFrom.halfW) * k,
          caliperDy: blendFrom.caliperDy + (target.caliperDy - blendFrom.caliperDy) * k,
          cursorAlpha: blendFrom.cursorAlpha + (target.cursorAlpha - blendFrom.cursorAlpha) * k,
          cursorLocalX: target.cursorLocalX,
          trailSpan: target.trailSpan
        };
      } else if (u >= BLEND_DUR) {
        blendFrom = null;
      }

      applyState(st);

      hasDrawn = true;
      lastT = t;
      lastState = st;
    },

    dispose() {
      if (els) {
        clearNode(els.gridLines);
        clearNode(els.paperHoles);
        clearNode(els.railTicks);
        clearNode(els.caliperTicks);
        clearNode(els.summaryTicks);
        clearNode(els.replayTrail);
      }
      for (let i = 0; i < rollerRibs.length; i++) {
        if (rollerRibs[i].parentNode) {
          rollerRibs[i].parentNode.removeChild(rollerRibs[i]);
        }
      }
      rollerRibs = [];
      els = null;
      lastState = null;
      blendFrom = null;
      hasDrawn = false;
      lastPulseClipState = '';
    }
  });
})();

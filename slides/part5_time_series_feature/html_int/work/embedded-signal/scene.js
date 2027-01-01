(function () {
  'use strict';

  const NS = 'http://www.w3.org/2000/svg';
  const SLIDE_ID = 'embedded-signal';

  // Bearing and signal timing constants
  // Shaft: 1 rev / 2 s clockwise (180 deg/s, ~30x slow motion)
  // Cage: 0.42 * shaft speed (75.6 deg/s), 8 balls -> 45 deg ball spacing
  // Ball-pass period: 45 / 75.6 = 0.595238 s, matching 200 samples per burst in Signals.early
  const SHAFT_DEG_PER_SEC = 180;
  const CAGE_RATIO = 0.42;
  const CAGE_DEG_PER_SEC = SHAFT_DEG_PER_SEC * CAGE_RATIO; // 75.6 deg/s
  const BALL_SPACING_DEG = 45;
  const SAMPLES_PER_BURST = 200;
  const BURST_PHASE_SAMPLE = 50;
  const BALL_PASS_PERIOD = BALL_SPACING_DEG / CAGE_DEG_PER_SEC; // ~0.595238 s
  const SAMPLES_PER_SEC = SAMPLES_PER_BURST / BALL_PASS_PERIOD; // 336 samples/s
  const HEAD_SAMPLE_START = 10000;

  // Scope geometry (shared coordinate functions)
  const PLOT_X = 458;
  const PLOT_W = 582; // ends at HEAD_X = 1040, matching head-dot cx
  const HEAD_X = PLOT_X + PLOT_W;
  const SCOPE_Y_MAX = 18;
  const SCOPE_HALF_H = 52; // ±18 maps to zero ± 52
  const HEALTHY_ZERO_Y = 310;
  const EARLY_ZERO_Y = 474;
  const TRACE_COL_PX = 2;
  const TRACE_COLS = Math.floor(PLOT_W / TRACE_COL_PX); // 291 columns of 2 px

  // Miniature window strip geometry (inside 60x40 strip; baseline x=5..55, y=20)
  const STRIP_X0 = 6;
  const STRIP_W = 48;
  const STRIP_COL_PX = 2;
  const STRIP_COLS = Math.floor(STRIP_W / STRIP_COL_PX); // 24 columns of 2 px
  const STRIP_ZERO_Y = 20;
  const STRIP_HALF_H = 15;
  const STRIP_START_X = 1048;
  const STRIP_END_X = 1114;
  const STRIP_H_Y = 290;
  const STRIP_E_Y = 454;

  // Sorter and lifter geometry
  const THRESHOLD = 2;
  const CARD_EXIT_X = 1296;
  const CARD_STAGE_X = 1305; // centered on 154 px platform (x=1302..1456)
  const CARD_REST_X = 1574;
  const CARD_H_Y = 440.45;   // 540 − (55 × 1.81)
  const CARD_E_LOW_Y = 414.6; // 540 − (55 × 2.28)
  const CARD_E_HIGH_Y = 252.6; // 378 − (55 × 2.28)
  const LIFTER_TOP_DY = -162; // 540 -> 378

  // Step 1 cycle: 9.6 s (within 6-10 s), holds finished cards for 3.30 s (5.80..9.10)
  const STEP1_CYCLE = 9.6;
  const STEP2_FEED_PERIOD = BALL_PASS_PERIOD * 5; // ~2.976 s, locked to every 5th ball pass

  // Copper trace polylines matching scene.svg paths inside #embedded-signal-pcb
  const TRACE_SPECS = [
    { group: 'H', color: 'var(--sk-blue-mid)', pts: [[1118, 298], [1168, 298], [1178, 308], [1178, 340]] },
    { group: 'H', color: 'var(--sk-blue-mid)', pts: [[1118, 310], [1188, 310], [1190, 312], [1190, 340]] },
    { group: 'H', color: 'var(--sk-blue-mid)', pts: [[1118, 322], [1198, 322], [1202, 326], [1202, 340]] },
    { group: 'E', color: 'var(--sk-accent)',   pts: [[1118, 462], [1198, 462], [1202, 458], [1202, 444]] },
    { group: 'E', color: 'var(--sk-accent)',   pts: [[1118, 474], [1188, 474], [1190, 472], [1190, 444]] },
    { group: 'E', color: 'var(--sk-accent)',   pts: [[1118, 486], [1168, 486], [1178, 476], [1178, 444]] },
    { group: 'O', color: 'var(--sk-blue-mid)', pts: [[1252, 380], [1266, 380], [1272, 386], [1272, 464], [1286, 464]] },
    { group: 'O', color: 'var(--sk-navy)',     pts: [[1252, 392], [1278, 392], [1278, 478], [1286, 478]] },
    { group: 'O', color: 'var(--sk-accent)',   pts: [[1252, 404], [1262, 404], [1266, 408], [1266, 492], [1286, 492]] }
  ];

  // Lifter lead-screw thread layout (inside rect x=1371..1387, y=366..540)
  const THREAD_COUNT = 17;
  const THREAD_SPACING = 10;
  const THREAD_TOP = 370;
  const THREAD_SPAN = THREAD_COUNT * THREAD_SPACING; // 170

  // Runtime state and cached element references
  let els = null;
  let hasData = false;
  let healthyData = null;
  let earlyData = null;
  let recLen = 10000;
  let rmsHealthy = 0;
  let rmsEarly = 0;
  let rmsHealthyStr = '–';
  let rmsEarlyStr = '–';
  let healthyToReview = false;
  let earlyToReview = true;
  let pulseBeads = [];
  let threadLines = [];
  let currentStep = 1;
  let lastLifterDy = NaN;
  let lastHealthyText = '';
  let lastEarlyText = '';
  let lastHealthyLedFill = '';

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function clamp01(v) {
    return v < 0 ? 0 : (v > 1 ? 1 : v);
  }

  function mod(a, b) {
    return ((a % b) + b) % b;
  }

  function lerp(a, b, f) {
    return a + (b - a) * f;
  }

  function easeInOutCubic(p) {
    const x = clamp01(p);
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  }

  function easeOutCubic(p) {
    const x = clamp01(p);
    return 1 - Math.pow(1 - x, 3);
  }

  function rangeProgress(u, t0, t1) {
    return clamp01((u - t0) / (t1 - t0));
  }

  function createSvgEl(tag, attrs) {
    const el = document.createElementNS(NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        el.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    return el;
  }

  function calcRMS(arr) {
    let sum = 0;
    const n = arr.length;
    for (let i = 0; i < n; i++) {
      const v = arr[i];
      sum += v * v;
    }
    return n > 0 ? Math.sqrt(sum / n) : 0;
  }

  function valToScopeY(val, zeroY) {
    return zeroY - (val / SCOPE_Y_MAX) * SCOPE_HALF_H;
  }

  function valToStripY(val) {
    return STRIP_ZERO_Y - (val / SCOPE_Y_MAX) * STRIP_HALF_H;
  }

  // Exact min/max column builder over two consecutive periods for seamless circular scrolling
  function buildDoubleTracePath(arr, zeroY) {
    const n = arr.length;
    const parts = new Array(TRACE_COLS * 2);
    for (let c = 0; c < TRACE_COLS * 2; c++) {
      const cm = c % TRACE_COLS;
      const i0 = Math.floor((cm * n) / TRACE_COLS);
      const i1 = Math.max(i0 + 1, Math.floor(((cm + 1) * n) / TRACE_COLS));
      let mn = Infinity;
      let mx = -Infinity;
      for (let i = i0; i < i1; i++) {
        const v = arr[i < n ? i : i % n];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      const x = (c * TRACE_COL_PX + TRACE_COL_PX * 0.5).toFixed(1);
      const yMin = valToScopeY(mx, zeroY).toFixed(1);
      const yMax = valToScopeY(mn, zeroY).toFixed(1);
      parts[c] = (c === 0 ? 'M' : 'L') + x + ' ' + yMin + 'L' + x + ' ' + yMax;
    }
    return parts.join('');
  }

  // Exact min/max column builder for miniature 1 s window strips
  function buildStripPath(arr) {
    const n = arr.length;
    const parts = new Array(STRIP_COLS);
    for (let c = 0; c < STRIP_COLS; c++) {
      const i0 = Math.floor((c * n) / STRIP_COLS);
      const i1 = Math.max(i0 + 1, Math.floor(((c + 1) * n) / STRIP_COLS));
      let mn = Infinity;
      let mx = -Infinity;
      for (let i = i0; i < i1; i++) {
        const v = arr[i];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
      }
      const x = (STRIP_X0 + c * STRIP_COL_PX + STRIP_COL_PX * 0.5).toFixed(1);
      const yTop = clamp(valToStripY(mx), 4, 36).toFixed(1);
      const yBot = clamp(valToStripY(mn), 4, 36).toFixed(1);
      parts[c] = (c === 0 ? 'M' : 'L') + x + ' ' + yTop + 'L' + x + ' ' + yBot;
    }
    return parts.join('');
  }

  function makeTrack(pts) {
    const segLens = [];
    let total = 0;
    for (let i = 1; i < pts.length; i++) {
      const len = Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
      segLens.push(len);
      total += len;
    }
    return { pts, segLens, total };
  }

  function sampleTrack(track, u) {
    const d = clamp01(u) * track.total;
    let acc = 0;
    for (let i = 0; i < track.segLens.length; i++) {
      const len = track.segLens[i];
      if (d <= acc + len || i === track.segLens.length - 1) {
        const f = len > 0 ? (d - acc) / len : 0;
        const a = track.pts[i];
        const b = track.pts[i + 1];
        return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
      }
      acc += len;
    }
    return track.pts[0];
  }

  function buildScopeTicks(container, zeroY) {
    container.textContent = '';
    const majors = [SCOPE_Y_MAX, 0, -SCOPE_Y_MAX];
    for (let i = 0; i < majors.length; i++) {
      const y = valToScopeY(majors[i], zeroY);
      container.appendChild(createSvgEl('line', {
        x1: 449, y1: y, x2: 456, y2: y,
        stroke: 'var(--sk-navy)', 'stroke-width': 2.5, 'stroke-linecap': 'round'
      }));
    }
    const minors = [SCOPE_Y_MAX * 0.5, -SCOPE_Y_MAX * 0.5];
    for (let i = 0; i < minors.length; i++) {
      const y = valToScopeY(minors[i], zeroY);
      container.appendChild(createSvgEl('line', {
        x1: 452, y1: y, x2: 456, y2: y,
        stroke: 'var(--sk-pale-border)', 'stroke-width': 2, 'stroke-linecap': 'round'
      }));
    }
  }

  function buildXTicks(container) {
    container.textContent = '';
    const majors = [456, 751, 1046];
    for (let i = 0; i < majors.length; i++) {
      container.appendChild(createSvgEl('line', {
        x1: majors[i], y1: 540, x2: majors[i], y2: 550,
        stroke: 'var(--sk-navy)', 'stroke-width': 2.5, 'stroke-linecap': 'round'
      }));
    }
    const minors = [603.5, 898.5];
    for (let i = 0; i < minors.length; i++) {
      container.appendChild(createSvgEl('line', {
        x1: minors[i], y1: 540, x2: minors[i], y2: 546,
        stroke: 'var(--sk-pale-border)', 'stroke-width': 2, 'stroke-linecap': 'round'
      }));
    }
  }

  function buildGateTicks(container) {
    container.textContent = '';
    const ticks = [
      { v: 0.5, len: 5, stroke: 'var(--sk-pale-border)', w: 2 },
      { v: 1.0, len: 7, stroke: 'var(--sk-blue-line)',   w: 2.2 },
      { v: 1.5, len: 5, stroke: 'var(--sk-pale-border)', w: 2 }
    ];
    for (let i = 0; i < ticks.length; i++) {
      const y = 540 - ticks[i].v * 55;
      container.appendChild(createSvgEl('line', {
        x1: 1736, y1: y, x2: 1736 + ticks[i].len, y2: y,
        stroke: ticks[i].stroke, 'stroke-width': ticks[i].w, 'stroke-linecap': 'round'
      }));
    }
  }

  function buildLifterThreads(container) {
    container.textContent = '';
    threadLines = [];
    for (let i = 0; i < THREAD_COUNT; i++) {
      const line = createSvgEl('line', {
        x1: 1372.5, y1: THREAD_TOP + i * THREAD_SPACING,
        x2: 1385.5, y2: THREAD_TOP + i * THREAD_SPACING + 2.5,
        stroke: 'var(--sk-pale-border)', 'stroke-width': 2, 'stroke-linecap': 'round', opacity: 0.85
      });
      container.appendChild(line);
      threadLines.push(line);
    }
  }

  function buildPcbPulses(container) {
    container.textContent = '';
    pulseBeads = [];
    for (let i = 0; i < TRACE_SPECS.length; i++) {
      const spec = TRACE_SPECS[i];
      const circle = createSvgEl('circle', {
        cx: spec.pts[0][0], cy: spec.pts[0][1], r: 3.1,
        fill: spec.color, stroke: 'var(--sk-card)', 'stroke-width': 1, opacity: 0
      });
      container.appendChild(circle);
      pulseBeads.push({
        el: circle,
        group: spec.group,
        phase: (i % 3) * 0.14,
        track: makeTrack(spec.pts)
      });
    }
  }

  function updateLifterThreads(dy) {
    if (Math.abs(dy - lastLifterDy) < 0.05) return;
    lastLifterDy = dy;
    const phase = mod((-dy) * 0.55, THREAD_SPACING);
    for (let i = 0; i < threadLines.length; i++) {
      const y = THREAD_TOP + mod(i * THREAD_SPACING + phase, THREAD_SPAN);
      const fadeTop = clamp01((y - THREAD_TOP) / 10);
      const fadeBot = clamp01((THREAD_TOP + THREAD_SPAN - y) / 10);
      const el = threadLines[i];
      el.setAttribute('y1', (y - 1.2).toFixed(1));
      el.setAttribute('y2', (y + 1.4).toFixed(1));
      el.setAttribute('opacity', (0.85 * Math.min(fadeTop, fadeBot)).toFixed(2));
    }
  }

  function setCardText(el, text, isHealthy) {
    if (isHealthy) {
      if (text !== lastHealthyText) {
        lastHealthyText = text;
        el.textContent = text;
      }
    } else if (text !== lastEarlyText) {
      lastEarlyText = text;
      el.textContent = text;
    }
  }

  function updateBeads(pIn, pOut, idleTime, idleAmp) {
    for (let i = 0; i < pulseBeads.length; i++) {
      const b = pulseBeads[i];
      let p = -1;
      let alpha = 0;
      if (b.group === 'H' || b.group === 'E') {
        if (pIn >= 0 && pIn <= 1) {
          p = clamp01((pIn - b.phase * 0.45) / (1 - b.phase * 0.45));
          alpha = Math.sin(Math.PI * p);
        } else if (idleAmp > 0) {
          p = mod(idleTime * 0.55 + i * 0.27, 1);
          alpha = idleAmp * Math.sin(Math.PI * p);
        }
      } else {
        if (pOut >= 0 && pOut <= 1) {
          p = clamp01((pOut - b.phase * 0.4) / (1 - b.phase * 0.4));
          alpha = Math.sin(Math.PI * p);
        } else if (idleAmp > 0) {
          p = mod(idleTime * 0.48 + i * 0.31, 1);
          alpha = idleAmp * 0.75 * Math.sin(Math.PI * p);
        }
      }
      if (alpha > 0.02 && p >= 0) {
        const pt = sampleTrack(b.track, p);
        b.el.setAttribute('cx', pt[0].toFixed(1));
        b.el.setAttribute('cy', pt[1].toFixed(1));
        b.el.setAttribute('opacity', alpha.toFixed(2));
      } else {
        b.el.setAttribute('opacity', '0');
      }
    }
  }

  Scene.register(SLIDE_ID, {
    setup(api) {
      const root = api.slide;
      const q = (id) => root.querySelector('#' + SLIDE_ID + '-' + id);

      els = {
        healthyCage: q('healthy-cage'),
        healthyShaft: q('healthy-shaft'),
        healthySensorLed: q('healthy-sensor-led'),
        earlyNotch: q('early-notch'),
        notchPulse: q('notch-pulse'),
        earlyCage: q('early-cage'),
        earlyShaft: q('early-shaft'),
        earlySensorPulse: q('early-sensor-pulse'),
        healthyWindowBg: q('healthy-window-bg'),
        healthyTraceGroup: q('healthy-trace-group'),
        healthyPath: q('healthy-path'),
        healthyHeadDot: q('healthy-head-dot'),
        healthyTicks: q('healthy-ticks'),
        earlyWindowBg: q('early-window-bg'),
        earlyBurstMarker: q('early-burst-marker'),
        earlyTraceGroup: q('early-trace-group'),
        earlyPath: q('early-path'),
        earlyHeadDot: q('early-head-dot'),
        earlyTicks: q('early-ticks'),
        xTicks: q('x-ticks'),
        stripHealthy: q('strip-healthy'),
        stripHealthyPath: q('strip-healthy-path'),
        stripEarly: q('strip-early'),
        stripEarlyPath: q('strip-early-path'),
        chipRing: q('chip-ring'),
        pcbPulses: q('pcb-pulses'),
        lifterThreads: q('lifter-threads'),
        gateBar: q('gate-bar'),
        gateTicks: q('gate-ticks'),
        lifterPlatform: q('lifter-platform'),
        cardHealthy: q('card-healthy'),
        cardHealthyVal: q('card-healthy-val'),
        cardEarly: q('card-early'),
        cardEarlyVal: q('card-early-val')
      };

      lastLifterDy = NaN;
      lastHealthyText = '';
      lastEarlyText = '';
      lastHealthyLedFill = '';
      currentStep = 1;

      if (els.healthyTicks) buildScopeTicks(els.healthyTicks, HEALTHY_ZERO_Y);
      if (els.earlyTicks) buildScopeTicks(els.earlyTicks, EARLY_ZERO_Y);
      if (els.xTicks) buildXTicks(els.xTicks);
      if (els.gateTicks) buildGateTicks(els.gateTicks);
      if (els.lifterThreads) buildLifterThreads(els.lifterThreads);
      if (els.pcbPulses) buildPcbPulses(els.pcbPulses);

      updateLifterThreads(0);
      setCardText(els.cardHealthyVal, '–', true);
      setCardText(els.cardEarlyVal, '–', false);

      // Load and validate global Signals without inventing fallback data
      if (typeof Signals === 'undefined' || !Signals.healthy || !Signals.early ||
          !Signals.healthy.length || !Signals.early.length) {
        hasData = false;
        return;
      }

      hasData = true;
      healthyData = Signals.healthy;
      earlyData = Signals.early;
      recLen = Math.min(healthyData.length, earlyData.length);

      // Full-record RMS computed once in setup
      rmsHealthy = calcRMS(healthyData);
      rmsEarly = calcRMS(earlyData);
      rmsHealthyStr = rmsHealthy.toFixed(2);
      rmsEarlyStr = rmsEarly.toFixed(2);
      healthyToReview = rmsHealthy >= THRESHOLD;
      earlyToReview = rmsEarly >= THRESHOLD;

      // Prebuild double-period 2 px min/max column paths and strip miniatures
      if (els.healthyPath) {
        els.healthyPath.setAttribute('d', buildDoubleTracePath(healthyData, HEALTHY_ZERO_Y));
      }
      if (els.earlyPath) {
        els.earlyPath.setAttribute('d', buildDoubleTracePath(earlyData, EARLY_ZERO_Y));
      }
      if (els.stripHealthyPath) {
        els.stripHealthyPath.setAttribute('d', buildStripPath(healthyData));
      }
      if (els.stripEarlyPath) {
        els.stripEarlyPath.setAttribute('d', buildStripPath(earlyData));
      }
    },

    step(n) {
      currentStep = n;
    },

    draw(api, t) {
      if (!els) return;
      const time = Math.max(0, t || 0);
      const stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      const stepElapsed = Math.max(0, time - stepStart);

      // Continuous synchronized kinematics: both shafts clockwise (1 rev / 2 s), cages at 0.42x
      const headSample = HEAD_SAMPLE_START + time * SAMPLES_PER_SEC;
      const bp = (headSample - BURST_PHASE_SAMPLE) / SAMPLES_PER_BURST;
      const cageDeg = bp * BALL_SPACING_DEG;
      const shaftDeg = cageDeg / CAGE_RATIO;

      const cageRot = 'rotate(' + mod(cageDeg, 360).toFixed(2) + ')';
      const shaftRot = 'rotate(' + mod(shaftDeg, 360).toFixed(2) + ')';
      els.healthyCage.setAttribute('transform', cageRot);
      els.healthyShaft.setAttribute('transform', shaftRot);
      els.earlyCage.setAttribute('transform', cageRot);
      els.earlyShaft.setAttribute('transform', shaftRot);

      // Ball-pass impact phase at the 6 o'clock notch (0 = exact strike, 0..1 = ring-down period)
      const notchAge = mod(bp, 1);
      const impact = notchAge < 0.03 ? notchAge / 0.03 : Math.exp(-(notchAge - 0.03) * 4.8);
      const isStep2 = currentStep >= 2;

      // Early notch & acoustic ring-down pulse arcs anchored at notch apex (0, 54)
      const notchW = (3.2 + (isStep2 ? 2.5 : 1.9) * impact).toFixed(2);
      els.earlyNotch.setAttribute('stroke-width', notchW);

      const pulseScale = (0.76 + 0.46 * clamp01(notchAge * 1.4)).toFixed(3);
      const pulseAlpha = (0.12 + (isStep2 ? 0.88 : 0.78) * impact).toFixed(2);
      els.notchPulse.setAttribute('transform', 'translate(0 54) scale(' + pulseScale + ') translate(0 -54)');
      els.notchPulse.setAttribute('opacity', pulseAlpha);

      // Transducer LEDs: steady calm pulse on healthy, impact flare on early (within housing bezel)
      const hBreath = 0.5 + 0.5 * Math.sin(time * 2.8);
      const hLedFill = hBreath > 0.45 ? 'var(--sk-pale-strong)' : 'var(--sk-card)';
      if (hLedFill !== lastHealthyLedFill) {
        lastHealthyLedFill = hLedFill;
        els.healthySensorLed.setAttribute('fill', hLedFill);
      }
      els.earlySensorPulse.setAttribute('r', (2.6 + 1.9 * impact).toFixed(2));
      els.earlySensorPulse.setAttribute('opacity', (0.45 + 0.55 * impact).toFixed(2));

      // Lockstep scrolling traces and live head dots
      if (hasData) {
        const frac = mod(headSample, recLen);
        const offsetPx = (frac / recLen) * PLOT_W;
        const tx = (PLOT_X - offsetPx).toFixed(2);
        els.healthyTraceGroup.setAttribute('transform', 'translate(' + tx + ' 0)');
        els.earlyTraceGroup.setAttribute('transform', 'translate(' + tx + ' 0)');

        const idx = Math.floor(frac) % recLen;
        const hY = clamp(valToScopeY(healthyData[idx], HEALTHY_ZERO_Y), HEALTHY_ZERO_Y - 58, HEALTHY_ZERO_Y + 58);
        const eY = clamp(valToScopeY(earlyData[idx], EARLY_ZERO_Y), EARLY_ZERO_Y - 58, EARLY_ZERO_Y + 58);
        els.healthyHeadDot.setAttribute('cy', hY.toFixed(1));
        els.healthyHeadDot.setAttribute('r', (4.6 + 0.6 * hBreath).toFixed(2));
        els.earlyHeadDot.setAttribute('cy', eY.toFixed(1));
        els.earlyHeadDot.setAttribute('r', (4.6 + 2.8 * impact).toFixed(2));
      }

      // Burst marker tracking the newest ring-down sweeping leftward from HEAD_X
      const burstX = (HEAD_X - 6 - notchAge * 11.7).toFixed(1);
      els.earlyBurstMarker.setAttribute('x', burstX);
      els.earlyBurstMarker.setAttribute('opacity', ((isStep2 ? 0.88 : 0.68) * impact).toFixed(2));

      if (currentStep <= 0) {
        // Safe pre-step state: live machines and scopes, no dispensed results yet
        els.healthyWindowBg.setAttribute('opacity', '0');
        els.earlyWindowBg.setAttribute('opacity', '0');
        els.stripHealthy.setAttribute('opacity', '0');
        els.stripEarly.setAttribute('opacity', '0');
        els.chipRing.setAttribute('opacity', '0');
        els.gateBar.setAttribute('opacity', '0.85');
        els.lifterPlatform.setAttribute('transform', 'translate(0 0)');
        updateLifterThreads(0);
        els.cardHealthy.setAttribute('opacity', '0');
        els.cardEarly.setAttribute('opacity', '0');
        setCardText(els.cardHealthyVal, '–', true);
        setCardText(els.cardEarlyVal, '–', false);
        updateBeads(-1, -1, time, 0.35);
        return;
      }

      if (currentStep === 1) {
        // Step 1: full 9.6 s signal-to-decision cycle (holds settled cards 5.80..9.10 s = 3.30 s)
        const u = mod(stepElapsed, STEP1_CYCLE);

        // Matched full-window capture highlight on both scopes (0.00..0.75 s)
        const capP = rangeProgress(u, 0.0, 0.75);
        const capAlpha = u < 0.75 ? Math.sin(Math.PI * capP) : 0;
        els.healthyWindowBg.setAttribute('x', PLOT_X);
        els.healthyWindowBg.setAttribute('width', PLOT_W);
        els.healthyWindowBg.setAttribute('opacity', (0.38 * capAlpha).toFixed(2));
        els.earlyWindowBg.setAttribute('x', PLOT_X);
        els.earlyWindowBg.setAttribute('width', PLOT_W);
        els.earlyWindowBg.setAttribute('opacity', (0.32 * capAlpha).toFixed(2));

        // Miniature waveform strips move along chutes into PCB edge connectors (0.30..1.72 s)
        const stripFadeIn = rangeProgress(u, 0.25, 0.55);
        const stripMove = easeInOutCubic(rangeProgress(u, 0.55, 1.72));
        const stripVis = u >= 0.25 && u <= 1.80 ? stripFadeIn * (u > 1.70 ? 1 - rangeProgress(u, 1.70, 1.80) : 1) : 0;
        const sx = lerp(STRIP_START_X, STRIP_END_X, stripMove).toFixed(1);
        els.stripHealthy.setAttribute('transform', 'translate(' + sx + ' ' + STRIP_H_Y + ')');
        els.stripHealthy.setAttribute('opacity', stripVis.toFixed(2));
        els.stripEarly.setAttribute('transform', 'translate(' + sx + ' ' + STRIP_E_Y + ')');
        els.stripEarly.setAttribute('opacity', stripVis.toFixed(2));

        // PCB copper-trace pulse beads and silicon chip RMS computation ring
        const pIn = (u >= 1.55 && u <= 2.38) ? rangeProgress(u, 1.55, 2.38) : -1;
        const pOut = (u >= 2.28 && u <= 2.98) ? rangeProgress(u, 2.28, 2.98) : -1;
        const idleAmp = (u > 2.98 && u < 9.10) ? 0.42 : 0.16;
        updateBeads(pIn, pOut, time, idleAmp);

        const chipP = (u >= 1.92 && u <= 2.82) ? Math.sin(Math.PI * rangeProgress(u, 1.92, 2.82)) : 0;
        els.chipRing.setAttribute('opacity', (0.95 * chipP).toFixed(2));
        els.chipRing.setAttribute('stroke-width', (2.6 + 2.0 * chipP).toFixed(2));

        // Smooth fade-out at end of cycle so loop wraps with zero jump
        const endFade = u > 9.10 ? 1 - rangeProgress(u, 9.10, 9.54) : 1;

        // Healthy RMS card (low card slides horizontally under threshold 2 gate)
        let hCardX = CARD_EXIT_X;
        let hCardY = CARD_H_Y;
        let hCardAlpha = 0;
        let hCardText = '–';
        if (u >= 2.65) {
          const hAppear = rangeProgress(u, 2.65, 2.86);
          const hStage = easeOutCubic(rangeProgress(u, 2.65, 2.92));
          const hSlide = easeInOutCubic(rangeProgress(u, 2.92, 3.98));
          hCardX = u < 2.92 ? lerp(CARD_EXIT_X, CARD_STAGE_X, hStage) : lerp(CARD_STAGE_X, CARD_REST_X, hSlide);
          hCardY = CARD_H_Y;
          hCardAlpha = hAppear * endFade;
          if (hasData && u >= 2.85) hCardText = rmsHealthyStr;
        }
        // Keep vertical target consistent with computed decision
        if (healthyToReview && u >= 4.25) {
          hCardY = CARD_E_HIGH_Y;
        }
        els.cardHealthy.setAttribute('transform', 'translate(' + hCardX.toFixed(1) + ' ' + hCardY.toFixed(1) + ')');
        els.cardHealthy.setAttribute('opacity', hCardAlpha.toFixed(2));
        setCardText(els.cardHealthyVal, hCardText, true);

        // Early RMS card (high card rides lifter above threshold 2 gate onto review deck)
        let eCardX = CARD_EXIT_X;
        let eCardY = CARD_E_LOW_Y;
        let eCardAlpha = 0;
        let eCardText = '–';
        let lifterDy = 0;

        if (u >= 3.70) {
          const eAppear = rangeProgress(u, 3.70, 3.90);
          const eStage = easeOutCubic(rangeProgress(u, 3.70, 4.18));
          const eLift = earlyToReview ? easeInOutCubic(rangeProgress(u, 4.25, 5.05)) : 0;
          const eSlide = easeInOutCubic(rangeProgress(u, 5.05, 5.80));
          eCardX = u < 5.05 ? lerp(CARD_EXIT_X, CARD_STAGE_X, eStage) : lerp(CARD_STAGE_X, CARD_REST_X, eSlide);
          eCardY = lerp(CARD_E_LOW_Y, CARD_E_HIGH_Y, eLift);
          eCardAlpha = eAppear * endFade;
          if (hasData && u >= 3.90) eCardText = rmsEarlyStr;

          if (earlyToReview) {
            if (u < 5.55) {
              lifterDy = LIFTER_TOP_DY * eLift;
            } else {
              lifterDy = LIFTER_TOP_DY * (1 - easeInOutCubic(rangeProgress(u, 5.55, 6.28)));
            }
          }
        }
        els.lifterPlatform.setAttribute('transform', 'translate(0 ' + lifterDy.toFixed(1) + ')');
        updateLifterThreads(lifterDy);
        els.cardEarly.setAttribute('transform', 'translate(' + eCardX.toFixed(1) + ' ' + eCardY.toFixed(1) + ')');
        els.cardEarly.setAttribute('opacity', eCardAlpha.toFixed(2));
        setCardText(els.cardEarlyVal, eCardText, false);

        // Threshold gate bar glows softly as cards are tested against slot height 2
        const gateCheck = (u >= 3.25 && u <= 5.15) ? 0.25 * Math.sin(Math.PI * rangeProgress(u, 3.25, 5.15)) : 0;
        els.gateBar.setAttribute('opacity', (0.78 + gateCheck).toFixed(2));
      } else {
        // Step 2: matched windows slide left off the scopes while fresh streams & notch passes continue feeding the chip
        const shiftPx = ((stepElapsed * SAMPLES_PER_SEC) / recLen) * PLOT_W;
        const winW = Math.max(0, PLOT_W - shiftPx);
        const winFade = winW > 0 ? clamp01(winW / 60) : 0;
        els.healthyWindowBg.setAttribute('x', PLOT_X);
        els.healthyWindowBg.setAttribute('width', winW.toFixed(1));
        els.healthyWindowBg.setAttribute('opacity', (0.28 * winFade).toFixed(2));
        els.earlyWindowBg.setAttribute('x', PLOT_X);
        els.earlyWindowBg.setAttribute('width', winW.toFixed(1));
        els.earlyWindowBg.setAttribute('opacity', (0.24 * winFade).toFixed(2));

        // Periodic live strips synchronized to every 5th ball pass feeding the PCB chip
        const feedU = mod(stepElapsed, STEP2_FEED_PERIOD) / STEP2_FEED_PERIOD;
        let stripAlpha = 0;
        let sx = STRIP_START_X;
        if (feedU <= 0.44) {
          const fin = rangeProgress(feedU, 0.0, 0.08);
          const mv = easeInOutCubic(rangeProgress(feedU, 0.06, 0.40));
          const fout = feedU > 0.36 ? 1 - rangeProgress(feedU, 0.36, 0.44) : 1;
          stripAlpha = fin * fout;
          sx = lerp(STRIP_START_X, STRIP_END_X, mv);
        }
        els.stripHealthy.setAttribute('transform', 'translate(' + sx.toFixed(1) + ' ' + STRIP_H_Y + ')');
        els.stripHealthy.setAttribute('opacity', stripAlpha.toFixed(2));
        els.stripEarly.setAttribute('transform', 'translate(' + sx.toFixed(1) + ' ' + STRIP_E_Y + ')');
        els.stripEarly.setAttribute('opacity', stripAlpha.toFixed(2));

        // Continuous trace beads & chip response pulse on each arriving strip
        const pIn2 = (feedU >= 0.36 && feedU <= 0.66) ? rangeProgress(feedU, 0.36, 0.66) : -1;
        const pOut2 = (feedU >= 0.60 && feedU <= 0.88) ? rangeProgress(feedU, 0.60, 0.88) : -1;
        updateBeads(pIn2, pOut2, time, 0.48);

        const chipP2 = (feedU >= 0.48 && feedU <= 0.82) ? Math.sin(Math.PI * rangeProgress(feedU, 0.48, 0.82)) : 0;
        els.chipRing.setAttribute('opacity', (0.78 * chipP2 + 0.14 * impact).toFixed(2));
        els.chipRing.setAttribute('stroke-width', (2.6 + 1.6 * chipP2).toFixed(2));

        // Cards remain settled in their respective trays with readable full-window RMS values
        els.lifterPlatform.setAttribute('transform', 'translate(0 0)');
        updateLifterThreads(0);
        els.cardHealthy.setAttribute('transform', 'translate(' + CARD_REST_X + ' ' + (healthyToReview ? CARD_E_HIGH_Y : CARD_H_Y) + ')');
        els.cardHealthy.setAttribute('opacity', '1');
        els.cardEarly.setAttribute('transform', 'translate(' + CARD_REST_X + ' ' + (earlyToReview ? CARD_E_HIGH_Y : CARD_E_LOW_Y) + ')');
        els.cardEarly.setAttribute('opacity', '1');
        setCardText(els.cardHealthyVal, hasData ? rmsHealthyStr : '–', true);
        setCardText(els.cardEarlyVal, hasData ? rmsEarlyStr : '–', false);
        els.gateBar.setAttribute('opacity', (0.85 + 0.15 * impact).toFixed(2));
      }
    },

    dispose() {
      if (els) {
        if (els.healthyTicks) els.healthyTicks.textContent = '';
        if (els.earlyTicks) els.earlyTicks.textContent = '';
        if (els.xTicks) els.xTicks.textContent = '';
        if (els.gateTicks) els.gateTicks.textContent = '';
        if (els.lifterThreads) els.lifterThreads.textContent = '';
        if (els.pcbPulses) els.pcbPulses.textContent = '';
        if (els.healthyPath) els.healthyPath.setAttribute('d', '');
        if (els.earlyPath) els.earlyPath.setAttribute('d', '');
        if (els.stripHealthyPath) els.stripHealthyPath.setAttribute('d', '');
        if (els.stripEarlyPath) els.stripEarlyPath.setAttribute('d', '');
      }
      els = null;
      healthyData = null;
      earlyData = null;
      pulseBeads = [];
      threadLines = [];
      hasData = false;
    }
  });
})();

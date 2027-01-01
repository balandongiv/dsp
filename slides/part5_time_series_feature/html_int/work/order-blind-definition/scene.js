Scene.register('order-blind-definition', {
  _state: null,

  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const P = 'order-blind-definition-';
    const q = (id) => root.querySelector('#' + P + id);

    const BASE_VALUES = [0, 2, -2];
    const N = BASE_VALUES.length;
    const SIGNED_SUM = BASE_VALUES.reduce((a, b) => a + b, 0);
    const MEAN_VAL = SIGNED_SUM / N;
    const SQ_SUM = BASE_VALUES.reduce((a, b) => a + b * b, 0);

    const fmt = (v) => (v === 0 ? '0' : v < 0 ? '−' + Math.abs(v) : String(v));
    const MEAN_TEXT = fmt(MEAN_VAL);
    const SQ_SUM_TEXT = String(SQ_SUM);
    const RMS_TEXT = '√(' + SQ_SUM + ' ÷ ' + N + ')';
    const DASH_TEXT = '–';

    // Exact permutation cycle visiting all 6 orders of (0, 2, -2)
    // Index 0 matches the static SVG layout [0, 2, -2].
    const PERMS = [
      [0, 2, -2],
      [2, -2, 0],
      [-2, 0, 2],
      [2, 0, -2],
      [0, -2, 2],
      [-2, 2, 0],
    ];

    const keyOf = (v) => (v === 0 ? '0' : v > 0 ? '2' : 'm2');

    // Shared coordinate mapping functions (single source of truth)
    const xForSlot = (slot) => 326 + slot * 130;
    const yForValue = (v) => 590 - v * 60;

    // Balance geometry matching static SVG
    const BEAM_PX = 945;
    const BEAM_PY = 516;
    const CRADLE_Y = -58;
    const CRADLE_X = { m2: -120, '0': 0, '2': 120 };
    const DEG_PER_UNIT = 4.5; // +2 -> +9 deg, -2 -> -9 deg

    // Tray geometry matching static SVG (8 unit squares = 240 x 120 px)
    const TRAY_X0 = 1300;
    const TRAY_Y0 = 394;
    const TRAY_H = 120;
    const TRAY_FLOOR = TRAY_Y0 + TRAY_H; // 514
    const SQ_PX_PER_UNIT_AREA = 240 / SQ_SUM; // 30 px width per unit of v^2 (4 -> 120 px)
    const SQ_BASE_X = { '2': 1300, m2: 1420, '0': 1300 };

    // Cycle choreography (9.4 s total, 2.88 s calm hold of finished state)
    const CYCLE = 9.4;
    const T_HOP_START = 0.40;
    const T_HOP_END = 1.40;
    const T_BEAT_START = [1.58, 2.74, 3.90];
    const T_BALL_START = [1.60, 2.76, 3.92];
    const T_BALL_END = [2.30, 3.46, 4.62];
    const T_SQ_START = [1.70, 2.86, 4.02];
    const T_SQ_END = [2.58, 3.74, 4.90];
    const T_MEAN_REVEAL = 5.08;
    const T_SUM_REVEAL = 5.28;
    const T_ARROW_PULSE = 5.48;
    const T_RMS_REVEAL = 5.66;
    const T_HOLD_END = 8.78;

    const mk = (tag, attrs, parent) => {
      const el = document.createElementNS(NS, tag);
      if (attrs) {
        for (const k in attrs) el.setAttribute(k, attrs[k]);
      }
      if (parent) parent.appendChild(el);
      return el;
    };

    const stemGuides = q('stem-guides');
    const ticksLayer = q('ticks-layer');
    const flyingLayer = q('flying-layer');

    if (stemGuides) stemGuides.replaceChildren();
    if (ticksLayer) ticksLayer.replaceChildren();
    if (flyingLayer) flyingLayer.replaceChildren();

    // Static-to-dynamic guide references
    const arcHop12 = q('arc-hop-12');
    const arcHop23 = q('arc-hop-23');
    const arcHop13 = q('arc-hop-13');
    const pathToMean = q('path-to-mean');
    const pathToTray = q('path-to-tray');

    const stems = {
      '0': q('stem-0'),
      '2': q('stem-2'),
      m2: q('stem-m2'),
    };
    const stemBalls = {
      '0': q('ball-0'),
      '2': q('ball-2'),
      m2: q('ball-m2'),
    };

    const beam = q('balance-beam');
    const meanReadout = q('mean-readout');
    const meanRect = meanReadout ? meanReadout.querySelector('rect') : null;
    const meanResult = q('mean-result');
    const meanBalls = {
      '0': q('mean-ball-0'),
      '2': q('mean-ball-2'),
      m2: q('mean-ball-m2'),
    };

    const squares = {
      '0': q('sq-0'),
      '2': q('sq-2'),
      m2: q('sq-m2'),
    };
    const trayBrace = q('tray-brace');
    const trayTotal = q('tray-total');
    const rmsArrow = q('rms-arrow');
    const rmsArrowParts = rmsArrow ? Array.from(rmsArrow.querySelectorAll('line, path')) : [];
    const rmsPlate = q('rms-plate');
    const rmsRect = rmsPlate ? rmsPlate.querySelector('rect') : null;
    const rmsValue = q('rms-value');

    // Dynamic elements built once in setup
    // 1. Fixed-height level guide lines confirming value stays unchanged during hop
    const levelGuides = {};
    for (let i = 0; i < N; i++) {
      const v = BASE_VALUES[i];
      const y = yForValue(v);
      levelGuides[keyOf(v)] = mk('line', {
        x1: '228',
        y1: String(y),
        x2: '626',
        y2: String(y),
        stroke: 'var(--sk-accent)',
        'stroke-width': '3',
        'stroke-dasharray': '8 8',
        'stroke-linecap': 'round',
        opacity: '0',
      }, stemGuides);
    }

    // 2. Faint ghost rings marking previous slot positions during swap (emphasized in Step 2)
    const ghostRings = {};
    for (let i = 0; i < N; i++) {
      const v = BASE_VALUES[i];
      ghostRings[keyOf(v)] = mk('circle', {
        cx: '0',
        cy: '0',
        r: '27',
        fill: 'none',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '3',
        'stroke-dasharray': '6 6',
        opacity: '0',
      }, stemGuides);
    }

    // 3. Slot capsule highlight gliding along the rail + active ball ring + Step 2 invariance overlays
    const slotCapsule = mk('rect', {
      x: '-29',
      y: '757',
      width: '58',
      height: '34',
      rx: '10',
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': '4',
      opacity: '0',
    }, ticksLayer);

    const activeBallRing = mk('circle', {
      cx: '0',
      cy: '0',
      r: '32',
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': '5.5',
      opacity: '0',
    }, ticksLayer);

    const zeroLockRing = mk('circle', {
      cx: '945',
      cy: '568',
      r: '13',
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': '4',
      opacity: '0',
    }, ticksLayer);

    const trayInvariantFrame = mk('rect', {
      x: String(TRAY_X0),
      y: String(TRAY_Y0),
      width: '240',
      height: String(TRAY_H),
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': '5',
      opacity: '0',
    }, ticksLayer);

    // 4. Flying ball copy (full-size r=30 matching juggle-ball-shell)
    const flyBall = mk('g', { opacity: '0' }, flyingLayer);
    mk('use', { href: '#' + P + 'juggle-ball-shell' }, flyBall);
    mk('circle', {
      cx: '0',
      cy: '0',
      r: '30',
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': '5',
    }, flyBall);
    const flyBallText = mk('text', {
      x: '0',
      y: '14',
      'font-family': 'inherit',
      'font-weight': '650',
      'font-size': '43',
      'text-anchor': 'middle',
      fill: 'var(--sk-navy)',
    }, flyBall);
    flyBallText.textContent = '0';

    // 5. Flying square copy for v = ±2 (120 x 120 native true area, scaled down over bridge)
    const flySquare = mk('g', { opacity: '0' }, flyingLayer);
    mk('rect', {
      x: '-60',
      y: '-60',
      width: '120',
      height: '120',
      fill: 'var(--sk-accent-soft)',
      stroke: 'var(--sk-accent)',
      'stroke-width': '5.5',
      'stroke-linejoin': 'round',
    }, flySquare);
    mk('line', {
      x1: '0', y1: '-58', x2: '0', y2: '58',
      stroke: 'var(--sk-accent)', 'stroke-width': '2.5',
      'stroke-dasharray': '6 6', opacity: '0.55',
    }, flySquare);
    mk('line', {
      x1: '-58', y1: '0', x2: '58', y2: '0',
      stroke: 'var(--sk-accent)', 'stroke-width': '2.5',
      'stroke-dasharray': '6 6', opacity: '0.55',
    }, flySquare);

    // 6. Flying zero marker for v = 0 (zero area sliver)
    const flyZero = mk('g', { opacity: '0' }, flyingLayer);
    mk('line', {
      x1: '0', y1: '-20', x2: '0', y2: '20',
      stroke: 'var(--sk-accent)', 'stroke-width': '6', 'stroke-linecap': 'round',
    }, flyZero);
    mk('circle', {
      cx: '0', cy: '0', r: '8',
      fill: 'var(--sk-accent-soft)', stroke: 'var(--sk-accent)', 'stroke-width': '4',
    }, flyZero);

    // 7. Zero-area landing seam pulse at tray floor
    const zeroSeamFlash = mk('g', { opacity: '0' }, flyingLayer);
    const zeroSeamLine = mk('line', {
      x1: '0', y1: String(TRAY_FLOOR), x2: '0', y2: String(TRAY_FLOOR - 32),
      stroke: 'var(--sk-accent)', 'stroke-width': '5.5', 'stroke-linecap': 'round',
    }, zeroSeamFlash);
    mk('circle', {
      cx: '0', cy: String(TRAY_FLOOR), r: '7',
      fill: 'var(--sk-accent)',
    }, zeroSeamFlash);

    const cache = new WeakMap();
    const setAttr = (el, name, val) => {
      if (!el) return;
      let rec = cache.get(el);
      if (!rec) { rec = {}; cache.set(el, rec); }
      const s = String(val);
      if (rec[name] !== s) {
        el.setAttribute(name, s);
        rec[name] = s;
      }
    };
    const setText = (el, val) => {
      if (!el) return;
      let rec = cache.get(el);
      if (!rec) { rec = {}; cache.set(el, rec); }
      if (rec.__txt !== val) {
        el.textContent = val;
        rec.__txt = val;
      }
    };

    this._state = {
      BASE_VALUES,
      N,
      MEAN_TEXT,
      SQ_SUM_TEXT,
      RMS_TEXT,
      DASH_TEXT,
      PERMS,
      keyOf,
      fmt,
      xForSlot,
      yForValue,
      BEAM_PX,
      BEAM_PY,
      CRADLE_Y,
      CRADLE_X,
      DEG_PER_UNIT,
      TRAY_X0,
      TRAY_Y0,
      TRAY_H,
      TRAY_FLOOR,
      SQ_PX_PER_UNIT_AREA,
      SQ_BASE_X,
      CYCLE,
      T_HOP_START,
      T_HOP_END,
      T_BEAT_START,
      T_BALL_START,
      T_BALL_END,
      T_SQ_START,
      T_SQ_END,
      T_MEAN_REVEAL,
      T_SUM_REVEAL,
      T_ARROW_PULSE,
      T_RMS_REVEAL,
      T_HOLD_END,
      arcHop12,
      arcHop23,
      arcHop13,
      pathToMean,
      pathToTray,
      stems,
      stemBalls,
      beam,
      meanReadout,
      meanRect,
      meanResult,
      meanBalls,
      squares,
      trayBrace,
      trayTotal,
      rmsArrowParts,
      rmsPlate,
      rmsRect,
      rmsValue,
      levelGuides,
      ghostRings,
      slotCapsule,
      activeBallRing,
      zeroLockRing,
      trayInvariantFrame,
      flyBall,
      flyBallText,
      flySquare,
      flyZero,
      zeroSeamFlash,
      zeroSeamLine,
      setAttr,
      setText,
      currentStep: 1,
      prevStep: 1,
      permStartOffset: 0,
      hasDrawn: false,
      lastT: 0,
      instantStep2: false,
    };

    // Clean initial state (no premature calculated results before arrival)
    setText(meanResult, DASH_TEXT);
    setText(trayTotal, DASH_TEXT);
    setText(rmsValue, DASH_TEXT);
    for (let i = 0; i < N; i++) {
      const k = keyOf(BASE_VALUES[i]);
      setAttr(meanBalls[k], 'opacity', '0');
      setAttr(squares[k], 'opacity', '0');
      setAttr(stems[k], 'transform', 'translate(' + xForSlot(i) + ' 0)');
      setAttr(stemBalls[k], 'transform', 'translate(0 ' + yForValue(BASE_VALUES[i]) + ')');
    }
    setAttr(beam, 'transform', 'translate(' + BEAM_PX + ' ' + BEAM_PY + ') rotate(0)');
  },

  step(n, api) {
    const s = this._state;
    if (!s) return;
    const next = n >= 2 ? 2 : 1;
    if (next === s.currentStep && s.hasDrawn) return;

    const prev = s.currentStep;
    s.prevStep = prev;
    s.currentStep = next;

    // Direct jump to Step 2 at slide open starts on an already rearranged order
    if (next === 2 && (!s.hasDrawn || s.lastT < 0.15)) {
      s.permStartOffset = 3;
      s.instantStep2 = true;
    } else if (next === 1 && (!s.hasDrawn || s.lastT < 0.15)) {
      s.permStartOffset = 0;
      s.instantStep2 = false;
    } else {
      // Live switch between Step 1 and Step 2: preserve cycle & offset for zero jump
      s.instantStep2 = false;
    }
  },

  draw(api, t) {
    const s = this._state;
    if (!s) return;

    const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
    const smoothstep = (a, b, x) => {
      const p = clamp((x - a) / (b - a), 0, 1);
      return p * p * (3 - 2 * p);
    };
    const easeInOutCubic = (p) =>
      p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2;
    const easeOutCubic = (p) => 1 - Math.pow(1 - p, 3);
    const easeInQuad = (p) => p * p;

    const cubicPt = (p, x0, y0, x1, y1, x2, y2, x3, y3) => {
      const m = 1 - p;
      const m2 = m * m;
      const p2 = p * p;
      const b0 = m2 * m;
      const b1 = 3 * m2 * p;
      const b2 = 3 * m * p2;
      const b3 = p2 * p;
      return {
        x: b0 * x0 + b1 * x1 + b2 * x2 + b3 * x3,
        y: b0 * y0 + b1 * y1 + b2 * y2 + b3 * y3,
      };
    };

    const quadPt = (p, x0, y0, x1, y1, x2, y2) => {
      const m = 1 - p;
      return {
        x: m * m * x0 + 2 * m * p * x1 + p * p * x2,
        y: m * m * y0 + 2 * m * p * y1 + p * p * y2,
      };
    };

    const underdampedUnitStep = (dt) => {
      if (dt <= 0) return 0;
      const omega = 13.0;
      const zeta = 0.44;
      const wd = omega * Math.sqrt(1 - zeta * zeta);
      const decay = Math.exp(-zeta * omega * dt);
      return 1 - decay * (Math.cos(wd * dt) + ((zeta * omega) / wd) * Math.sin(wd * dt));
    };

    const popScale = (elapsed, peak) => {
      if (elapsed <= 0 || elapsed >= 0.42) return 1;
      return 1 + (peak - 1) * Math.sin((elapsed / 0.42) * Math.PI) * Math.exp(-2.8 * elapsed);
    };

    const beamCradleWorld = (lx, ly, deg) => {
      const r = (deg * Math.PI) / 180;
      const c = Math.cos(r);
      const sn = Math.sin(r);
      return {
        x: s.BEAM_PX + lx * c - ly * sn,
        y: s.BEAM_PY + lx * sn + ly * c,
      };
    };

    const beamAngleFromArrivals = (timeU, order) => {
      let deg = 0;
      for (let i = 0; i < s.N; i++) {
        const elapsed = timeU - s.T_BALL_END[i];
        if (elapsed > 0) {
          const v = order[i];
          if (v === 0) {
            deg += 1.9 * Math.exp(-7.0 * elapsed) * Math.sin(16.0 * elapsed);
          } else {
            deg += v * s.DEG_PER_UNIT * underdampedUnitStep(elapsed);
          }
        }
      }
      return deg;
    };

    const safeT = Math.max(0, t);
    s.hasDrawn = true;
    s.lastT = safeT;

    const cycleIdx = Math.floor(safeT / s.CYCLE);
    const u = safeT - cycleIdx * s.CYCLE;

    const fromOrder = s.PERMS[(s.permStartOffset + cycleIdx) % s.PERMS.length];
    const toOrder = s.PERMS[(s.permStartOffset + cycleIdx + 1) % s.PERMS.length];

    // Smooth Step 2 emphasis blend (0 = Step 1, 1 = Step 2)
    const stepElapsed = Math.max(0, safeT - (api.stepStarted || 0));
    let step2Blend = 0;
    if (s.currentStep === 2) {
      step2Blend = s.instantStep2 ? 1 : smoothstep(0, 0.55, stepElapsed);
    } else if (s.prevStep === 2) {
      step2Blend = 1 - smoothstep(0, 0.55, stepElapsed);
    }

    // Slot lookup maps for fromOrder and toOrder
    const fromSlotOf = {};
    const toSlotOf = {};
    for (let i = 0; i < s.N; i++) {
      fromSlotOf[s.keyOf(fromOrder[i])] = i;
      toSlotOf[s.keyOf(toOrder[i])] = i;
    }

    // Compute exact tray packing x-positions for toOrder (true areas)
    const packX = [];
    let cursor = s.TRAY_X0;
    for (let i = 0; i < s.N; i++) {
      packX.push(cursor);
      const v = toOrder[i];
      if (v !== 0) cursor += v * v * s.SQ_PX_PER_UNIT_AREA;
    }

    const { setAttr, setText } = s;

    // 1. Subtle continuous flow along dashed guide paths (two independent rhythms)
    setAttr(s.pathToMean, 'stroke-dashoffset', (-(safeT * 22) % 19).toFixed(2));
    setAttr(s.pathToTray, 'stroke-dashoffset', (-(safeT * 17) % 19).toFixed(2));

    // 2. Determine swap progress and which hop arcs are used
    const isHopping = u >= s.T_HOP_START && u <= s.T_HOP_END;
    const hopP = isHopping
      ? easeInOutCubic((u - s.T_HOP_START) / (s.T_HOP_END - s.T_HOP_START))
      : u < s.T_HOP_START ? 0 : 1;
    const hopEnv = isHopping ? Math.sin(clamp((u - s.T_HOP_START) / (s.T_HOP_END - s.T_HOP_START), 0, 1) * Math.PI) : 0;

    let use12 = false;
    let use23 = false;
    let use13 = false;
    for (let i = 0; i < s.N; i++) {
      const k = s.keyOf(s.BASE_VALUES[i]);
      const a = fromSlotOf[k];
      const b = toSlotOf[k];
      if (a === b) continue;
      const mn = Math.min(a, b);
      const mx = Math.max(a, b);
      if (mn === 0 && mx === 2) use13 = true;
      else if (mn === 0 && mx === 1) use12 = true;
      else if (mn === 1 && mx === 2) use23 = true;
    }

    // Highlight one primary hop arc in orange during swap; secondary arcs turn blue-line
    const primaryArc = use13 ? '13' : use12 ? '12' : '23';
    const paintArc = (el, id, used) => {
      if (!el) return;
      if (isHopping && used) {
        const isPrimary = id === primaryArc;
        setAttr(el, 'stroke', isPrimary ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        setAttr(el, 'stroke-width', isPrimary ? '4.5' : '3.5');
        setAttr(el, 'opacity', isPrimary ? (0.45 + 0.55 * hopEnv).toFixed(3) : (0.35 + 0.50 * hopEnv).toFixed(3));
        setAttr(el, 'stroke-dashoffset', (-(u * 38) % 17).toFixed(2));
      } else {
        setAttr(el, 'stroke', 'var(--sk-pale-border)');
        setAttr(el, 'stroke-width', '2.5');
        setAttr(el, 'opacity', '0.85');
        setAttr(el, 'stroke-dashoffset', '0');
      }
    };
    paintArc(s.arcHop12, '12', use12);
    paintArc(s.arcHop23, '23', use23);
    paintArc(s.arcHop13, '13', use13);

    // 3. Position stems, carriages, balls (independent natural bobbing!), and value guides
    const bobFreq = { '0': 1.05, '2': 1.31, m2: 0.89 };
    const bobPhase = { '0': 0.2, '2': 2.1, m2: 4.3 };
    const activeBeatIdx =
      u >= s.T_BEAT_START[0] && u < s.T_BEAT_START[1] ? 0 :
      u >= s.T_BEAT_START[1] && u < s.T_BEAT_START[2] ? 1 :
      u >= s.T_BEAT_START[2] && u < s.T_SQ_END[2] + 0.14 ? 2 : -1;

    const fadeReset = smoothstep(s.T_HOLD_END, s.T_HOLD_END + 0.48, u);
    const aliveOpacity = (1 - fadeReset).toFixed(3);

    for (let i = 0; i < s.N; i++) {
      const v = s.BASE_VALUES[i];
      const k = s.keyOf(v);
      const a = fromSlotOf[k];
      const b = toSlotOf[k];
      const x0 = s.xForSlot(a);
      const x1 = s.xForSlot(b);
      const stemX = x0 + (x1 - x0) * hopP;

      const baseY = s.yForValue(v);
      const span = Math.abs(b - a);
      const hopLift = isHopping && span > 0 ? -(14 + span * 9) * hopEnv : 0;

      // Gentle independent breathing when poised on stems
      const bobScale = isHopping ? 0.25 : 1.0;
      const bobY = 2.6 * bobScale * Math.sin(safeT * bobFreq[k] * Math.PI * 2 * 0.42 + bobPhase[k]);

      // Small launch recoil on the active stem ball as copies leave
      let beatDip = 0;
      if (activeBeatIdx >= 0 && toOrder[activeBeatIdx] === v) {
        const dtB = u - s.T_BALL_START[activeBeatIdx];
        if (dtB >= 0 && dtB < 0.35) {
          beatDip = 6.5 * Math.sin((dtB / 0.35) * Math.PI) * Math.exp(-3.5 * dtB);
        }
      }

      const ballY = baseY + hopLift + bobY + beatDip;
      setAttr(s.stems[k], 'transform', 'translate(' + stemX.toFixed(2) + ' 0)');
      setAttr(s.stemBalls[k], 'transform', 'translate(0 ' + ballY.toFixed(2) + ')');

      // Fixed-height guide flash for moving stems during hop
      const guideOpacity = isHopping && span > 0 ? (0.28 + 0.42 * hopEnv) : 0;
      setAttr(s.levelGuides[k], 'opacity', guideOpacity.toFixed(3));

      // Ghost rings marking previous slot positions (especially visible in Step 2)
      const ghostFade =
        u >= s.T_HOP_START && u < s.T_HOP_END + 0.90 && span > 0
          ? smoothstep(s.T_HOP_START, s.T_HOP_START + 0.2, u) *
            (1 - smoothstep(s.T_HOP_END + 0.2, s.T_HOP_END + 0.90, u)) *
            (0.20 + 0.55 * step2Blend)
          : 0;
      setAttr(s.ghostRings[k], 'transform', 'translate(' + x0 + ' ' + baseY + ')');
      setAttr(s.ghostRings[k], 'opacity', ghostFade.toFixed(3));
    }

    // 4. Active beat highlight capsule on the rail + orange ring on the active stem ball
    if (activeBeatIdx >= 0) {
      const av = toOrder[activeBeatIdx];
      const ak = s.keyOf(av);
      const ax = s.xForSlot(activeBeatIdx);
      const baseAY = s.yForValue(av);
      const bobY = 2.6 * Math.sin(safeT * bobFreq[ak] * Math.PI * 2 * 0.42 + bobPhase[ak]);
      const dtB = u - s.T_BALL_START[activeBeatIdx];
      const beatDip = dtB >= 0 && dtB < 0.35 ? 6.5 * Math.sin((dtB / 0.35) * Math.PI) * Math.exp(-3.5 * dtB) : 0;
      const beatEnd = s.T_SQ_END[activeBeatIdx] + 0.14;
      const beatEnv =
        smoothstep(s.T_BEAT_START[activeBeatIdx], s.T_BEAT_START[activeBeatIdx] + 0.10, u) *
        (1 - smoothstep(beatEnd - 0.12, beatEnd, u));
      setAttr(s.slotCapsule, 'transform', 'translate(' + ax + ' 0)');
      setAttr(s.slotCapsule, 'opacity', beatEnv.toFixed(3));
      setAttr(s.activeBallRing, 'transform', 'translate(' + ax + ' ' + (baseAY + bobY + beatDip).toFixed(2) + ')');
      setAttr(s.activeBallRing, 'opacity', beatEnv.toFixed(3));
    } else {
      setAttr(s.slotCapsule, 'opacity', '0');
      setAttr(s.activeBallRing, 'opacity', '0');
    }

    // 5. Balance beam rotation (live physical spring superposition + poised breathing)
    let beamAngle = beamAngleFromArrivals(u, toOrder);
    const breatheEnv =
      (smoothstep(0.0, 0.25, u) * (1 - smoothstep(1.30, 1.55, u)) * 0.28 +
        smoothstep(5.40, 5.90, u) * (1 - fadeReset) * 0.45);
    beamAngle += breatheEnv * Math.sin(safeT * 2.15);
    if (u >= s.T_HOLD_END) beamAngle *= 1 - fadeReset;
    setAttr(s.beam, 'transform', 'translate(' + s.BEAM_PX + ' ' + s.BEAM_PY + ') rotate(' + beamAngle.toFixed(3) + ')');

    // 6. Mean balls seated on the balance beam
    for (let i = 0; i < s.N; i++) {
      const v = toOrder[i];
      const k = s.keyOf(v);
      const landed = u >= s.T_BALL_END[i];
      setAttr(s.meanBalls[k], 'opacity', landed ? aliveOpacity : '0');
    }

    // 7. Flying ball copy (one at a time, exact sub-pixel hand-off into rotated cradle)
    let showFlyBall = false;
    for (let i = 0; i < s.N; i++) {
      if (u >= s.T_BALL_START[i] && u < s.T_BALL_END[i]) {
        showFlyBall = true;
        const p = easeInOutCubic((u - s.T_BALL_START[i]) / (s.T_BALL_END[i] - s.T_BALL_START[i]));
        const v = toOrder[i];
        const k = s.keyOf(v);
        const startX = s.xForSlot(i);
        const startY = s.yForValue(v);
        const landDeg = beamAngleFromArrivals(s.T_BALL_END[i], toOrder);
        const end = beamCradleWorld(s.CRADLE_X[k], s.CRADLE_Y, landDeg);
        const c1x = startX + (end.x - startX) * 0.36;
        const c1y = Math.max(384, Math.min(startY, end.y) - 66);
        const c2x = startX + (end.x - startX) * 0.72;
        const c2y = Math.max(384, end.y - 68);
        const pt = cubicPt(p, startX, startY, c1x, c1y, c2x, c2y, end.x, end.y);
        setAttr(s.flyBall, 'transform', 'translate(' + pt.x.toFixed(2) + ' ' + pt.y.toFixed(2) + ')');
        setText(s.flyBallText, s.fmt(v));
        setAttr(s.flyBall, 'opacity', '1');
        break;
      }
    }
    if (!showFlyBall) setAttr(s.flyBall, 'opacity', '0');

    // 8. Tray squares packed strictly in arrival order (true 120 x 120 areas, 0 = zero-width seam)
    for (let i = 0; i < s.N; i++) {
      const v = toOrder[i];
      const k = s.keyOf(v);
      const sqEl = s.squares[k];
      const tx = packX[i] - s.SQ_BASE_X[k];
      const dtL = u - s.T_SQ_END[i];
      if (dtL >= 0) {
        if (v !== 0) {
          const sy = 1 - 0.085 * Math.exp(-9.5 * dtL) * Math.cos(19.0 * dtL);
          setAttr(
            sqEl,
            'transform',
            'translate(' + tx + ' ' + s.TRAY_FLOOR + ') scale(1 ' + sy.toFixed(4) + ') translate(0 ' + (-s.TRAY_FLOOR) + ')'
          );
        } else {
          setAttr(sqEl, 'transform', 'translate(' + tx + ' 0)');
        }
        setAttr(sqEl, 'opacity', aliveOpacity);
      } else {
        setAttr(sqEl, 'transform', 'translate(' + tx + ' 0)');
        setAttr(sqEl, 'opacity', '0');
      }
    }

    // 9. Flying square / zero marker (clear upper corridor, scales smoothly inside its own tray slot)
    let showFlySq = false;
    let showFlyZero = false;
    let showZeroSeam = false;
    for (let i = 0; i < s.N; i++) {
      const v = toOrder[i];
      const dtZero = u - s.T_SQ_END[i];
      if (v === 0 && dtZero >= 0 && dtZero < 0.50) {
        showZeroSeam = true;
        const zOp = (1 - dtZero / 0.50).toFixed(3);
        const zH = 38 * Math.sin(clamp(dtZero / 0.50, 0, 1) * Math.PI);
        setAttr(s.zeroSeamFlash, 'transform', 'translate(' + packX[i] + ' 0)');
        setAttr(s.zeroSeamLine, 'y2', (s.TRAY_FLOOR - 8 - zH).toFixed(2));
        setAttr(s.zeroSeamFlash, 'opacity', zOp);
      }

      if (u >= s.T_SQ_START[i] && u < s.T_SQ_END[i]) {
        const rawP = (u - s.T_SQ_START[i]) / (s.T_SQ_END[i] - s.T_SQ_START[i]);
        const startX = s.xForSlot(i);
        const startY = s.yForValue(v);
        const widthPx = v === 0 ? 0 : v * v * s.SQ_PX_PER_UNIT_AREA;
        const targetX = v === 0 ? packX[i] : packX[i] + widthPx / 2;
        const targetY = v === 0 ? s.TRAY_FLOOR : s.TRAY_Y0 + s.TRAY_H / 2;

        // Smooth corridor above balance balls (y=410 max) and below Mean/Tray labels (y=344)
        const BRIDGE_SCALE = 0.34; // 40.8 px square -> spans y 359.6..400.4 at y=380
        const BRIDGE_Y = 380;
        const intakeX = 1288;
        const flatLen = (intakeX - 634) + Math.max(0, targetX - intakeX);
        const segAEnd = 0.27;
        const segCEnd = 0.80;

        let x, y, sc;
        if (rawP < segAEnd) {
          const lp = rawP / segAEnd;
          const ep = 0.35 * easeInQuad(lp) + 0.65 * lp;
          const cx = startX + (634 - startX) * 0.48;
          const cy = Math.min(startY, 456) - 44;
          const pt = quadPt(ep, startX, startY, cx, cy, 634, 456);
          x = pt.x;
          y = pt.y;
          sc = BRIDGE_SCALE;
        } else if (rawP < segCEnd) {
          const lp = (rawP - segAEnd) / (segCEnd - segAEnd);
          const dist = lp * flatLen;
          if (dist <= intakeX - 634) {
            const bp = dist / (intakeX - 634);
            const pt = cubicPt(bp, 634, 456, 840, 368, 1100, 368, intakeX, BRIDGE_Y);
            x = pt.x;
            y = pt.y;
          } else {
            const rp = clamp((dist - (intakeX - 634)) / Math.max(1, targetX - intakeX), 0, 1);
            x = intakeX + (targetX - intakeX) * rp;
            y = BRIDGE_Y;
          }
          sc = BRIDGE_SCALE;
        } else {
          const dp = easeOutCubic((rawP - segCEnd) / (1 - segCEnd));
          x = targetX;
          y = BRIDGE_Y + (targetY - BRIDGE_Y) * dp;
          sc = BRIDGE_SCALE + (1 - BRIDGE_SCALE) * dp;
        }

        if (v === 0) {
          showFlyZero = true;
          setAttr(s.flyZero, 'transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')');
          setAttr(s.flyZero, 'opacity', '1');
        } else {
          showFlySq = true;
          setAttr(
            s.flySquare,
            'transform',
            'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ') scale(' + sc.toFixed(4) + ')'
          );
          setAttr(s.flySquare, 'opacity', '1');
        }
        break;
      }
    }
    if (!showFlySq) setAttr(s.flySquare, 'opacity', '0');
    if (!showFlyZero) setAttr(s.flyZero, 'opacity', '0');
    if (!showZeroSeam) setAttr(s.zeroSeamFlash, 'opacity', '0');

    // 10. Results reveal ("–" until all 3 samples arrive) + clean fade back to "–" before next cycle
    const showMeanVal = safeT >= s.T_MEAN_REVEAL;
    const showSumVal = safeT >= s.T_SUM_REVEAL;
    const showRmsVal = safeT >= s.T_RMS_REVEAL;

    setText(s.meanResult, showMeanVal ? s.MEAN_TEXT : s.DASH_TEXT);
    setText(s.trayTotal, showSumVal ? s.SQ_SUM_TEXT : s.DASH_TEXT);
    setText(s.rmsValue, showRmsVal ? s.RMS_TEXT : s.DASH_TEXT);

    const meanPop = popScale(u - s.T_MEAN_REVEAL, 1.13);
    const sumPop = popScale(u - s.T_SUM_REVEAL, 1.14);
    const rmsPop = popScale(u - s.T_RMS_REVEAL, 1.11);

    setAttr(s.meanReadout, 'transform', 'translate(945 616) scale(' + meanPop.toFixed(4) + ') translate(-945 -616)');
    setAttr(s.trayTotal, 'transform', 'translate(1648 454) scale(' + sumPop.toFixed(4) + ') translate(-1648 -454)');
    setAttr(s.rmsPlate, 'transform', 'translate(1420 626) scale(' + rmsPop.toFixed(4) + ') translate(-1420 -626)');

    // Sequential single-focus orange flashes during reveal chain
    const meanFlash = u >= s.T_MEAN_REVEAL && u < s.T_SUM_REVEAL;
    const sumFlash = u >= s.T_SUM_REVEAL && u < s.T_ARROW_PULSE;
    const arrowFlash = u >= s.T_ARROW_PULSE && u < s.T_RMS_REVEAL;
    const rmsFlash = u >= s.T_RMS_REVEAL && u < s.T_RMS_REVEAL + 0.24;

    setAttr(s.meanRect, 'stroke', meanFlash ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
    setAttr(s.meanRect, 'stroke-width', meanFlash ? '5' : '3.5');

    setAttr(s.trayBrace, 'stroke', sumFlash ? 'var(--sk-accent)' : 'var(--sk-navy)');
    setAttr(s.trayBrace, 'stroke-width', sumFlash ? '5.5' : '4');

    const arrowColor = arrowFlash ? 'var(--sk-accent)' : 'var(--sk-blue-line)';
    const arrowW = arrowFlash ? '5.5' : '4';
    for (let i = 0; i < s.rmsArrowParts.length; i++) {
      setAttr(s.rmsArrowParts[i], 'stroke', arrowColor);
      setAttr(s.rmsArrowParts[i], 'stroke-width', arrowW);
    }

    setAttr(s.rmsRect, 'stroke', rmsFlash ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
    setAttr(s.rmsRect, 'stroke-width', rmsFlash ? '5' : '3.5');

    // 11. Step 2 invariance spotlight during the calm hold (one gentle accent at a time)
    if (step2Blend > 0.01 && u >= 5.95 && u < s.T_HOLD_END) {
      const holdT = u - 5.95;
      const zeroPulse = Math.sin(clamp(holdT / 1.15, 0, 1) * Math.PI);
      const trayPulse = Math.sin(clamp((holdT - 1.25) / 1.15, 0, 1) * Math.PI);
      setAttr(s.zeroLockRing, 'opacity', (zeroPulse * 0.85 * step2Blend * (1 - fadeReset)).toFixed(3));
      setAttr(s.trayInvariantFrame, 'opacity', (trayPulse * 0.85 * step2Blend * (1 - fadeReset)).toFixed(3));
    } else {
      setAttr(s.zeroLockRing, 'opacity', '0');
      setAttr(s.trayInvariantFrame, 'opacity', '0');
    }
  },

  dispose() {
    this._state = null;
  },
});

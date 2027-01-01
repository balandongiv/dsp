(() => {
  'use strict';

  const ID = 'relative-peak-definition';
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const DASH = '\u2013';

  // Exact teaching values from the slide text, all ratios calculated here
  const STATES = [
    { peak: 4, rms: 1 },
    { peak: 6, rms: 3 },
  ];
  for (let i = 0; i < STATES.length; i += 1) {
    STATES[i].ratio = STATES[i].peak / STATES[i].rms;
    STATES[i].count = Math.round(STATES[i].ratio);
  }
  const S0 = STATES[0];
  const S1 = STATES[1];
  const MAX_VAL = 6;
  const DELTA_PEAK = S1.peak - S0.peak;
  const DELTA_RMS = S1.rms - S0.rms;

  // Shared coordinate mapping matching scene.svg.js pixel-for-pixel
  const Y_ZERO = 660;
  const PX_PER_UNIT = 56;
  const mapY = (v) => Y_ZERO - v * PX_PER_UNIT;

  const X_PEAK_ROPE = 762;
  const X_RMS_ROPE = 1092;
  const X_SEG = 816;
  const X_RULER_LEFT = 912;
  const X_RULER_RIGHT = 1008;
  const X_RULER_CENTER = 960;

  // Equation slot centers from scene.svg.js
  const POS_L_NUM = { x: 286, y: 495 };
  const POS_L_DEN = { x: 286, y: 601 };
  const POS_L_RES = { x: 458, y: 548 };
  const POS_R_NUM = { x: 1342, y: 495 };
  const POS_R_DEN = { x: 1342, y: 601 };
  const POS_R_RES = { x: 1500, y: 548 };

  // Dial geometry from scene.svg.js (0 -> 0 deg, 2 -> -30 deg, 4 -> -60 deg)
  const DIAL_CX = 1608;
  const DIAL_CY = 622;
  const DIAL_DEG_PER_UNIT = -15;
  const TICK2_X = 1711.5;
  const TICK2_Y = 562.5;
  const mapDialDeg = (ratio) => ratio * DIAL_DEG_PER_UNIT;

  // 10.0 s seamless comparison cycle (2.8 s finished-state hold)
  const CYCLE = 10.0;

  const T_CLIMB_START = 2.35;
  const T_PEAK_TOP = 3.55;
  const T_RMS_TOP = 3.85;
  const T_HOLD_END = 8.12;
  const T_RETURN_END = 9.35;

  const T_L_NUM_GO = 0.75;
  const T_L_NUM_HIT = 1.25;
  const T_L_DEN_GO = 0.85;
  const T_L_DEN_HIT = 1.35;
  const T_L_RES_POP = 1.45;

  const T_R_NUM_GO = 4.35;
  const T_R_NUM_HIT = 4.85;
  const T_R_DEN_GO = 4.45;
  const T_R_DEN_HIT = 4.95;
  const T_R_RES_POP = 5.05;

  // Precomputed cubic Bezier token arcs (clear p1, p2, m/s^2 plaque, and remember plate)
  const PATH_L_NUM = [
    { x: X_PEAK_ROPE, y: mapY(S0.peak) },
    { x: 610, y: 442 },
    { x: 430, y: 458 },
    POS_L_NUM,
  ];
  const PATH_L_DEN = [
    { x: X_RMS_ROPE, y: mapY(S0.rms) },
    { x: 840, y: 626 },
    { x: 510, y: 624 },
    POS_L_DEN,
  ];
  const PATH_R_NUM = [
    { x: X_PEAK_ROPE, y: mapY(S1.peak) },
    { x: 990, y: 338 },
    { x: 1215, y: 392 },
    POS_R_NUM,
  ];
  const PATH_R_DEN = [
    { x: X_RMS_ROPE, y: mapY(S1.rms) },
    { x: 1180, y: 520 },
    { x: 1258, y: 578 },
    POS_R_DEN,
  ];
  const PATH_RES_TO_DIAL = [
    { x: 1545, y: 569 },
    { x: 1564, y: 582 },
    { x: 1581, y: 596 },
    { x: 1595, y: 611 },
  ];

  // Runtime state held between setup and dispose
  let currentStep = 1;
  let refs = null;
  let cache = new WeakMap();

  function clamp01(x) {
    return x < 0 ? 0 : x > 1 ? 1 : x;
  }

  function easeInOutCubic(x) {
    const t = clamp01(x);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function easeOutCubic(x) {
    const t = clamp01(x);
    return 1 - Math.pow(1 - t, 3);
  }

  function easeOutBack(x) {
    const t = clamp01(x);
    const c1 = 1.70158;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
  }

  function smoothstep(a, b, x) {
    const t = clamp01((x - a) / (b - a));
    return t * t * (3 - 2 * t);
  }

  function cubicPt(pts, u) {
    const t = clamp01(u);
    const mt = 1 - t;
    const mt2 = mt * mt;
    const t2 = t * t;
    const a = mt2 * mt;
    const b = 3 * mt2 * t;
    const c = 3 * mt * t2;
    const d = t2 * t;
    return {
      x: a * pts[0].x + b * pts[1].x + c * pts[2].x + d * pts[3].x,
      y: a * pts[0].y + b * pts[1].y + c * pts[2].y + d * pts[3].y,
    };
  }

  function cubicD(pts) {
    return (
      'M' + pts[0].x + ' ' + pts[0].y +
      ' C' + pts[1].x + ' ' + pts[1].y +
      ' ' + pts[2].x + ' ' + pts[2].y +
      ' ' + pts[3].x + ' ' + pts[3].y
    );
  }

  function fmt(n) {
    return Math.round(n * 100) / 100;
  }

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          node.setAttribute(k, String(attrs[k]));
        }
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function clearGroup(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function setAttr(node, name, val) {
    if (!node) return;
    const str = String(val);
    let rec = cache.get(node);
    if (!rec) {
      rec = Object.create(null);
      cache.set(node, rec);
    }
    if (rec[name] !== str) {
      rec[name] = str;
      node.setAttribute(name, str);
    }
  }

  function setText(node, val) {
    if (!node) return;
    const str = String(val);
    let rec = cache.get(node);
    if (!rec) {
      rec = Object.create(null);
      cache.set(node, rec);
    }
    if (rec.__text !== str) {
      rec.__text = str;
      node.textContent = str;
    }
  }

  function pulseFactor(phase, hitTime, dur) {
    if (phase < hitTime || phase > hitTime + dur) return 0;
    const u = (phase - hitTime) / dur;
    return Math.sin(u * Math.PI) * (1 - 0.35 * u);
  }

  function buildSegmentPool(parent, unitLen, count) {
    const segH = unitLen * PX_PER_UNIT;
    const pool = [];
    for (let i = 0; i < count; i += 1) {
      const g = el('g', { opacity: '0' }, parent);

      // Subtle flat highlight frame revealed during counting ripple
      const hi = el('rect', {
        x: -12,
        y: -(segH - 1),
        width: 24,
        height: segH - 2,
        rx: 9,
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': 3.5,
        opacity: 0,
      }, g);

      // Exact top and bottom length seam marks (aligned to exact integer units)
      el('line', {
        x1: -13,
        y1: -segH,
        x2: 13,
        y2: -segH,
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        'stroke-linecap': 'round',
      }, g);
      el('line', {
        x1: -13,
        y1: 0,
        x2: 13,
        y2: 0,
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        'stroke-linecap': 'round',
      }, g);

      // Rounded navy rope casing matching the main RMS rope
      el('rect', {
        x: -8,
        y: -(segH - 2.5),
        width: 16,
        height: Math.max(8, segH - 5),
        rx: 7,
        fill: 'var(--sk-navy)',
      }, g);

      // Flat blue rope core
      el('rect', {
        x: -4.5,
        y: -(segH - 6),
        width: 9,
        height: Math.max(4, segH - 12),
        rx: 4.5,
        fill: 'var(--sk-blue-mid)',
      }, g);

      // Rope weave dashes
      el('line', {
        x1: 0,
        y1: -(segH - 10),
        x2: 0,
        y2: -10,
        stroke: 'var(--sk-pale-strong)',
        'stroke-width': 2.2,
        'stroke-dasharray': '6 9',
        'stroke-linecap': 'round',
      }, g);

      // Ferrule tie rings at both segment ends
      el('rect', {
        x: -8.5,
        y: -(segH - 5),
        width: 17,
        height: 4.5,
        rx: 2,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 1.8,
      }, g);
      el('rect', {
        x: -8.5,
        y: -9.5,
        width: 17,
        height: 4.5,
        rx: 2,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 1.8,
      }, g);

      pool.push({ g, hi, segH, index: i });
    }
    return pool;
  }

  function buildToken(parent, value, isPeak) {
    const g = el('g', { opacity: '0' }, parent);
    el('rect', {
      x: -30,
      y: -31,
      width: 60,
      height: 62,
      rx: 14,
      fill: isPeak ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)',
      stroke: isPeak ? 'var(--sk-accent)' : 'var(--sk-blue-mid)',
      'stroke-width': 3.5,
    }, g);
    const tx = el('text', {
      x: 0,
      y: 17,
      'text-anchor': 'middle',
      'font-family': 'inherit',
      'font-weight': '650',
      'font-size': 48,
      fill: 'var(--sk-navy)',
    }, g);
    tx.textContent = String(value);
    return g;
  }

  function buildRuler(rulerGroup) {
    clearGroup(rulerGroup);

    // Zero baseline notches firmly grounded inside the ruler shoulders
    el('line', {
      x1: X_RULER_LEFT,
      y1: Y_ZERO,
      x2: X_RULER_LEFT + 18,
      y2: Y_ZERO,
      stroke: 'var(--sk-navy)',
      'stroke-width': 4,
      'stroke-linecap': 'round',
    }, rulerGroup);
    el('line', {
      x1: X_RULER_RIGHT - 18,
      y1: Y_ZERO,
      x2: X_RULER_RIGHT,
      y2: Y_ZERO,
      stroke: 'var(--sk-navy)',
      'stroke-width': 4,
      'stroke-linecap': 'round',
    }, rulerGroup);

    // Major ticks (0, 2, 4, 6) labeled >= 40 px with >= 20 px clearance to ticks
    for (let v = 0; v <= MAX_VAL; v += 1) {
      const y = mapY(v);
      const major = v % 2 === 0;
      const tickLen = major ? 14 : 10;
      const stroke = major ? 'var(--sk-navy)' : 'var(--sk-blue-line)';
      const sw = major ? 4 : 3;

      el('line', {
        x1: X_RULER_LEFT,
        y1: y,
        x2: X_RULER_LEFT + tickLen,
        y2: y,
        stroke,
        'stroke-width': sw,
        'stroke-linecap': 'round',
      }, rulerGroup);
      el('line', {
        x1: X_RULER_RIGHT - tickLen,
        y1: y,
        x2: X_RULER_RIGHT,
        y2: y,
        stroke,
        'stroke-width': sw,
        'stroke-linecap': 'round',
      }, rulerGroup);

      if (major) {
        const label = el('text', {
          x: X_RULER_CENTER,
          y: v === 0 ? Y_ZERO + 12 : y + 13,
          'text-anchor': 'middle',
          'font-family': 'inherit',
          'font-weight': '650',
          'font-size': 45,
          fill: 'var(--sk-navy)',
        }, rulerGroup);
        label.textContent = String(v);
      }
    }

    // Step 2: Equal-unit bridges linking Peak/RMS ropes to the central m/s^2 ruler
    const unitGroup = el('g', { opacity: '0' }, rulerGroup);
    const peakBridges = [];
    for (let v = 1; v <= S1.peak; v += 1) {
      const y = mapY(v);
      const line = el('line', {
        x1: X_PEAK_ROPE,
        y1: y,
        x2: X_RULER_LEFT - 2,
        y2: y,
        stroke: 'var(--sk-accent)',
        'stroke-width': 2.5,
        'stroke-dasharray': '6 7',
        'stroke-linecap': 'round',
        opacity: 0,
      }, unitGroup);
      peakBridges.push({ v, y, line });
    }
    const rmsBridges = [];
    for (let v = 1; v <= S1.rms; v += 1) {
      const y = mapY(v);
      const line = el('line', {
        x1: X_RULER_RIGHT + 2,
        y1: y,
        x2: X_RMS_ROPE,
        y2: y,
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': 2.5,
        'stroke-dasharray': '6 7',
        'stroke-linecap': 'round',
        opacity: 0,
      }, unitGroup);
      rmsBridges.push({ v, y, line });
    }

    // Step 3: Proportional growth bars (base height vs added +2 units on both lanes)
    const growthGroup = el('g', { opacity: '0' }, rulerGroup);
    // Peak slot x = 783..793 (clear of rope 770 and segment stack 806)
    const peakBaseY = mapY(S0.peak);
    el('rect', {
      x: 783,
      y: peakBaseY,
      width: 10,
      height: Y_ZERO - peakBaseY,
      rx: 4,
      fill: 'var(--sk-accent-soft)',
      stroke: 'var(--sk-accent)',
      'stroke-width': 1.8,
    }, growthGroup);
    el('line', {
      x1: 772,
      y1: peakBaseY,
      x2: 802,
      y2: peakBaseY,
      stroke: 'var(--sk-accent)',
      'stroke-width': 2.5,
      'stroke-dasharray': '5 5',
      'stroke-linecap': 'round',
    }, growthGroup);
    const peakDeltaBar = el('rect', {
      x: 783,
      y: peakBaseY,
      width: 10,
      height: 0,
      rx: 4,
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 1.8,
      opacity: 0,
    }, growthGroup);

    // RMS slot x = 1054..1064 (clear of guide arrow 1020 and rope 1084)
    const rmsBaseY = mapY(S0.rms);
    el('rect', {
      x: 1054,
      y: rmsBaseY,
      width: 10,
      height: Y_ZERO - rmsBaseY,
      rx: 4,
      fill: 'var(--sk-pale-strong)',
      stroke: 'var(--sk-blue-mid)',
      'stroke-width': 1.8,
    }, growthGroup);
    el('line', {
      x1: 1044,
      y1: rmsBaseY,
      x2: 1082,
      y2: rmsBaseY,
      stroke: 'var(--sk-blue-mid)',
      'stroke-width': 2.5,
      'stroke-dasharray': '5 5',
      'stroke-linecap': 'round',
    }, growthGroup);
    const rmsDeltaBar = el('rect', {
      x: 1054,
      y: rmsBaseY,
      width: 10,
      height: 0,
      rx: 4,
      fill: 'var(--sk-blue-mid)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 1.8,
      opacity: 0,
    }, growthGroup);

    // Dynamic active tick indicator pips seated flush on the ruler shoulders
    const peakPip = el('rect', {
      x: X_RULER_LEFT + 2,
      y: -5,
      width: 14,
      height: 10,
      rx: 5,
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2,
    }, rulerGroup);
    const rmsPip = el('rect', {
      x: X_RULER_RIGHT - 16,
      y: -5,
      width: 14,
      height: 10,
      rx: 5,
      fill: 'var(--sk-blue-mid)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2,
    }, rulerGroup);

    return {
      peakPip,
      rmsPip,
      unitGroup,
      peakBridges,
      rmsBridges,
      growthGroup,
      peakDeltaBar,
      rmsDeltaBar,
    };
  }

  function buildSegments(segGroup) {
    clearGroup(segGroup);
    const poolA = buildSegmentPool(segGroup, S0.rms, S0.count);
    const poolB = buildSegmentPool(segGroup, S1.rms, S1.count);

    // Crisp horizontal alignment caliper line tying stacked top directly to Peak rope top
    const caliper = el('g', { opacity: '0' }, segGroup);
    el('line', {
      x1: X_PEAK_ROPE + 2,
      y1: 0,
      x2: X_SEG + 18,
      y2: 0,
      stroke: 'var(--sk-navy)',
      'stroke-width': 3,
      'stroke-dasharray': '7 5',
      'stroke-linecap': 'round',
    }, caliper);
    el('circle', {
      cx: X_SEG + 18,
      cy: 0,
      r: 4.5,
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2,
    }, caliper);

    return { poolA, poolB, caliper };
  }

  function buildFlow(flowGroup) {
    clearGroup(flowGroup);

    // Guide trails shown softly while tokens travel
    const trailAttrs = (stroke) => ({
      fill: 'none',
      stroke,
      'stroke-width': 3,
      'stroke-dasharray': '8 8',
      'stroke-linecap': 'round',
      opacity: 0,
    });
    const trailLNum = el('path', Object.assign({ d: cubicD(PATH_L_NUM) }, trailAttrs('var(--sk-accent)')), flowGroup);
    const trailLDen = el('path', Object.assign({ d: cubicD(PATH_L_DEN) }, trailAttrs('var(--sk-blue-mid)')), flowGroup);
    const trailRNum = el('path', Object.assign({ d: cubicD(PATH_R_NUM) }, trailAttrs('var(--sk-accent)')), flowGroup);
    const trailRDen = el('path', Object.assign({ d: cubicD(PATH_R_DEN) }, trailAttrs('var(--sk-blue-mid)')), flowGroup);

    // Traveling value chips (48 px numerals)
    const tokLNum = buildToken(flowGroup, S0.peak, true);
    const tokLDen = buildToken(flowGroup, S0.rms, false);
    const tokRNum = buildToken(flowGroup, S1.peak, true);
    const tokRDen = buildToken(flowGroup, S1.rms, false);

    // Step 2: Shared m/s^2 plaque highlight collar and traveling horizontal unit dots
    const unitCollar = el('rect', {
      x: 902,
      y: 164,
      width: 116,
      height: 56,
      rx: 13,
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': 3.5,
      opacity: 0,
    }, flowGroup);

    const peakUnitDots = [];
    for (let v = 1; v <= S1.peak; v += 1) {
      const y = mapY(v);
      const notch = el('line', {
        x1: X_PEAK_ROPE - 9,
        y1: y,
        x2: X_PEAK_ROPE + 9,
        y2: y,
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        'stroke-linecap': 'round',
        opacity: 0,
      }, flowGroup);
      const dot = el('circle', {
        cx: X_PEAK_ROPE,
        cy: y,
        r: 4.5,
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 1.8,
        opacity: 0,
      }, flowGroup);
      peakUnitDots.push({ v, y, notch, dot });
    }
    const rmsUnitDots = [];
    for (let v = 1; v <= S1.rms; v += 1) {
      const y = mapY(v);
      const notch = el('line', {
        x1: X_RMS_ROPE - 9,
        y1: y,
        x2: X_RMS_ROPE + 9,
        y2: y,
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        'stroke-linecap': 'round',
        opacity: 0,
      }, flowGroup);
      const dot = el('circle', {
        cx: X_RMS_ROPE,
        cy: y,
        r: 4.5,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 1.8,
        opacity: 0,
      }, flowGroup);
      rmsUnitDots.push({ v, y, notch, dot });
    }

    // Step 3: Arithmetic (= 2) -> ratio dial pivot connector + pulses on dial tick 2 and = 2 ring
    const dialLinkGroup = el('g', { opacity: '0' }, flowGroup);
    el('path', {
      d: cubicD(PATH_RES_TO_DIAL),
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': 3.5,
      'stroke-dasharray': '7 6',
      'stroke-linecap': 'round',
    }, dialLinkGroup);
    const dialLinkDots = [
      el('circle', { cx: 0, cy: 0, r: 5, fill: 'var(--sk-accent)', stroke: 'var(--sk-navy)', 'stroke-width': 1.8 }, dialLinkGroup),
      el('circle', { cx: 0, cy: 0, r: 5, fill: 'var(--sk-accent)', stroke: 'var(--sk-navy)', 'stroke-width': 1.8 }, dialLinkGroup),
    ];

    const dialTickPulse = el('circle', {
      cx: TICK2_X,
      cy: TICK2_Y,
      r: 14,
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': 3.5,
      opacity: 0,
    }, flowGroup);
    const resRightPulse = el('circle', {
      cx: POS_R_RES.x,
      cy: POS_R_RES.y,
      r: 50,
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': 3.5,
      opacity: 0,
    }, flowGroup);

    return {
      trailLNum,
      trailLDen,
      trailRNum,
      trailRDen,
      tokLNum,
      tokLDen,
      tokRNum,
      tokRDen,
      unitCollar,
      peakUnitDots,
      rmsUnitDots,
      dialLinkGroup,
      dialLinkDots,
      dialTickPulse,
      resRightPulse,
    };
  }

  function updatePool(pool, phase, tStart, travelDur, fadeStart, fadeEnd, rippleT, accentRipple) {
    const u = clamp01((phase - tStart) / travelDur);
    const tx = X_RMS_ROPE + (X_SEG - X_RMS_ROPE) * easeInOutCubic(u);
    const stackY = Y_ZERO - 12 * Math.sin(u * Math.PI);
    const fadeOut = 1 - smoothstep(fadeStart, fadeEnd, phase);
    const opacity = smoothstep(tStart, tStart + 0.12, phase) * fadeOut;
    const cyclePos = (rippleT % (pool.length * 0.52 + 0.4)) / 0.52;

    for (let i = 0; i < pool.length; i += 1) {
      const seg = pool[i];
      const distance = Math.abs(cyclePos - i);
      const highlight = u === 1 && phase < fadeStart && distance < 0.85
        ? Math.cos((distance / 0.85) * (Math.PI / 2))
        : 0;
      setAttr(seg.g, 'opacity', fmt(opacity));
      if (opacity > 0.005) {
        setAttr(seg.g, 'transform', 'translate(' + fmt(tx) + ' ' + fmt(stackY - i * seg.segH) + ')');
      }
      setAttr(seg.hi, 'opacity', fmt(highlight));
      setAttr(seg.hi, 'stroke', accentRipple ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
    }
  }

  function updateToken(tok, trail, pts, phase, tGo, tHit) {
    if (phase < tGo || phase >= tHit) {
      setAttr(tok, 'opacity', 0);
      setAttr(trail, 'opacity', 0);
      return;
    }

    const raw = clamp01((phase - tGo) / (tHit - tGo));
    const pt = cubicPt(pts, easeInOutCubic(raw));
    const target = pts[3];
    const distance = Math.hypot(pt.x - target.x, pt.y - target.y);
    const opacity = smoothstep(0, 0.14, raw) * smoothstep(55, 86, distance);
    const scale = 0.94 + 0.06 * easeOutBack(clamp01(raw / 0.25));
    setAttr(tok, 'opacity', fmt(opacity));
    setAttr(tok, 'transform', 'translate(' + fmt(pt.x) + ' ' + fmt(pt.y) + ') scale(' + fmt(scale) + ')');
    setAttr(trail, 'opacity', fmt(0.48 * Math.sin(raw * Math.PI)));
  }

  function setEquationValue(node, value, time, arrival) {
    const arrived = time >= arrival;
    const opacity = arrived
      ? smoothstep(arrival, arrival + 0.12, time)
      : 1 - smoothstep(arrival - 0.22, arrival - 0.10, time);
    setText(node, arrived ? value : DASH);
    setAttr(node, 'opacity', fmt(opacity));
  }

  function setScaledAround(node, cx, cy, s) {
    if (Math.abs(s - 1) < 0.002) {
      setAttr(node, 'transform', '');
    } else {
      setAttr(
        node,
        'transform',
        'translate(' + cx + ' ' + cy + ') scale(' + fmt(s) + ') translate(' + (-cx) + ' ' + (-cy) + ')'
      );
    }
  }

  function setup(api) {
    const slide = api && api.slide;
    if (!slide) return;
    const q = (suffix) => slide.querySelector('#' + ID + '-' + suffix);

    cache = new WeakMap();
    const rulerGroup = q('ruler-ticks');
    const segGroup = q('rms-segments');
    const flowGroup = q('flow-layer');

    refs = {
      peakGuide: q('peak-guide'),
      rmsGuide: q('rms-guide'),
      peakRopeCasing: q('peak-rope-casing'),
      peakRope: q('peak-rope'),
      peakRopeWeave: q('peak-rope-weave'),
      rmsRopeCasing: q('rms-rope-casing'),
      rmsRope: q('rms-rope'),
      rmsRopeWeave: q('rms-rope-weave'),
      peakClimber: q('peak-climber'),
      rmsClimber: q('rms-climber'),

      eqLeftHalo: q('eq-left-halo'),
      eqLeftNumPill: q('eq-left-num-pill'),
      eqLeftNum: q('eq-left-num'),
      eqLeftDenPill: q('eq-left-den-pill'),
      eqLeftDen: q('eq-left-den'),
      eqLeftResRing: q('eq-left-res-ring'),
      eqLeftRes: q('eq-left-res'),

      eqRightHalo: q('eq-right-halo'),
      eqRightNumPill: q('eq-right-num-pill'),
      eqRightNum: q('eq-right-num'),
      eqRightDenPill: q('eq-right-den-pill'),
      eqRightDen: q('eq-right-den'),
      eqRightResRing: q('eq-right-res-ring'),
      eqRightRes: q('eq-right-res'),

      dialSweep: q('dial-sweep'),
      ratioPointer: q('ratio-pointer'),
      ratioPointerTip: q('ratio-pointer-tip'),

      ruler: rulerGroup ? buildRuler(rulerGroup) : null,
      segs: segGroup ? buildSegments(segGroup) : null,
      flow: flowGroup ? buildFlow(flowGroup) : null,
    };
  }

  function step(n) {
    const num = Number(n);
    if (!Number.isFinite(num) || num < 1) {
      currentStep = 1;
    } else if (num > 3) {
      currentStep = 3;
    } else {
      currentStep = Math.round(num);
    }
  }

  function draw(api, t) {
    if (!refs) return;

    const tNow = typeof t === 'number' && Number.isFinite(t) ? Math.max(0, t) : 0;
    const stepStart = api && typeof api.stepStarted === 'number' && Number.isFinite(api.stepStarted)
      ? api.stepStarted
      : 0;
    const stepElapsed = Math.max(0, tNow - stepStart);
    const phase = tNow % CYCLE;
    const firstPass = tNow < CYCLE;

    // Instant full step overlay when jumping straight to Step 2/3 at t = 0
    const instant = tNow < 0.05 && stepElapsed < 0.05;
    const step2Blend = currentStep === 2 ? (instant ? 1 : smoothstep(0, 0.45, stepElapsed)) : 0;
    const step3Blend = currentStep === 3 ? (instant ? 1 : smoothstep(0, 0.45, stepElapsed)) : 0;

    // Instantaneous climber heights along the continuous 10 s cycle
    let peak = S0.peak;
    let rms = S0.rms;
    let peakRock = 0;
    let rmsRock = 0;

    if (phase < T_CLIMB_START) {
      peak = S0.peak;
      rms = S0.rms;
    } else if (phase < T_RMS_TOP) {
      // Peak lifts slightly faster to 6 while RMS continues climbing to 3, pulling the ratio down further
      const uP = clamp01((phase - T_CLIMB_START) / (T_PEAK_TOP - T_CLIMB_START));
      const uR = clamp01((phase - T_CLIMB_START) / (T_RMS_TOP - T_CLIMB_START));
      peak = S0.peak + DELTA_PEAK * easeInOutCubic(uP);
      rms = S0.rms + DELTA_RMS * easeInOutCubic(uR);
      peakRock = 3.0 * Math.sin(uP * Math.PI * 4) * Math.sin(uP * Math.PI);
      rmsRock = -3.2 * Math.sin(uR * Math.PI * 5) * Math.sin(uR * Math.PI);
    } else if (phase < T_HOLD_END) {
      peak = S1.peak;
      rms = S1.rms;
    } else if (phase < T_RETURN_END) {
      const uRet = clamp01((phase - T_HOLD_END) / (T_RETURN_END - T_HOLD_END));
      const eRet = easeInOutCubic(uRet);
      peak = S1.peak - DELTA_PEAK * eRet;
      rms = S1.rms - DELTA_RMS * eRet;
      peakRock = -2.0 * Math.sin(uRet * Math.PI);
      rmsRock = 2.0 * Math.sin(uRet * Math.PI);
    } else {
      peak = S0.peak;
      rms = S0.rms;
    }

    const peakY = mapY(peak);
    const rmsY = mapY(rms);
    const ratio = peak / rms;

    // Subtle independent ambient sway around each climber's exact (0,0) tie-in carabiner
    const peakSway = 1.35 * Math.sin(tNow * 1.7 + 0.3) + peakRock;
    const rmsSway = -1.55 * Math.sin(tNow * 2.15 + 1.4) + rmsRock;

    setAttr(refs.peakClimber, 'transform', 'translate(' + X_PEAK_ROPE + ' ' + fmt(peakY) + ') rotate(' + fmt(peakSway) + ')');
    setAttr(refs.rmsClimber, 'transform', 'translate(' + X_RMS_ROPE + ' ' + fmt(rmsY) + ') rotate(' + fmt(rmsSway) + ')');

    // True-length vertical ropes down to ground anchors at y = 660
    const pYStr = fmt(peakY);
    const rYStr = fmt(rmsY);
    setAttr(refs.peakRopeCasing, 'y1', pYStr);
    setAttr(refs.peakRope, 'y1', pYStr);
    setAttr(refs.peakRopeWeave, 'y1', pYStr);
    setAttr(refs.rmsRopeCasing, 'y1', rYStr);
    setAttr(refs.rmsRope, 'y1', rYStr);
    setAttr(refs.rmsRopeWeave, 'y1', rYStr);

    // Horizontal tracking guides extend from ropes to ruler edges on first opening
    const guideExt = firstPass && tNow < 0.35
      ? 0.38 + 0.62 * easeOutCubic(tNow / 0.35)
      : 1;
    if (guideExt >= 0.999) {
      setAttr(refs.peakGuide, 'transform', 'translate(0 ' + pYStr + ')');
      setAttr(refs.rmsGuide, 'transform', 'translate(0 ' + rYStr + ')');
    } else {
      setAttr(
        refs.peakGuide,
        'transform',
        'translate(' + X_PEAK_ROPE + ' ' + pYStr + ') scale(' + fmt(guideExt) + ' 1) translate(' + (-X_PEAK_ROPE) + ' 0)'
      );
      setAttr(
        refs.rmsGuide,
        'transform',
        'translate(' + X_RMS_ROPE + ' ' + rYStr + ') scale(' + fmt(guideExt) + ' 1) translate(' + (-X_RMS_ROPE) + ' 0)'
      );
    }

    // Ruler shoulder pips pinned at exact heights
    if (refs.ruler) {
      setAttr(refs.ruler.peakPip, 'transform', 'translate(0 ' + pYStr + ')');
      setAttr(refs.ruler.rmsPip, 'transform', 'translate(0 ' + rYStr + ')');

      // Step 2: Equal-unit horizontal bridges on both ropes
      setAttr(refs.ruler.unitGroup, 'opacity', fmt(step2Blend));
      if (step2Blend > 0.005) {
        for (let i = 0; i < refs.ruler.peakBridges.length; i += 1) {
          const b = refs.ruler.peakBridges[i];
          const vis = smoothstep(b.v - 0.35, b.v + 0.05, peak);
          setAttr(b.line, 'opacity', fmt(vis * 0.58));
        }
        for (let i = 0; i < refs.ruler.rmsBridges.length; i += 1) {
          const b = refs.ruler.rmsBridges[i];
          const vis = smoothstep(b.v - 0.35, b.v + 0.05, rms);
          setAttr(b.line, 'opacity', fmt(vis * 0.62));
        }
      }

      // Step 3: Proportional growth bars comparing +2 on Peak (base 4) vs +2 on RMS (base 1)
      setAttr(refs.ruler.growthGroup, 'opacity', fmt(step3Blend));
      if (step3Blend > 0.005) {
        const pDelta = Math.max(0, peak - S0.peak);
        const rDelta = Math.max(0, rms - S0.rms);
        const pH = pDelta * PX_PER_UNIT;
        const rH = rDelta * PX_PER_UNIT;
        setAttr(refs.ruler.peakDeltaBar, 'y', fmt(mapY(S0.peak) - pH));
        setAttr(refs.ruler.peakDeltaBar, 'height', fmt(pH));
        setAttr(refs.ruler.peakDeltaBar, 'opacity', pH > 2 ? 1 : 0);
        setAttr(refs.ruler.rmsDeltaBar, 'y', fmt(mapY(S0.rms) - rH));
        setAttr(refs.ruler.rmsDeltaBar, 'height', fmt(rH));
        setAttr(refs.ruler.rmsDeltaBar, 'opacity', rH > 2 ? 1 : 0);
      }
    }

    // Stacked RMS-long comparison rope segments beside Peak rope
    if (refs.segs) {
      // Reserve bold accent ripple for Steps 1-2; Step 3 keeps orange focused on the dial pointer
      const useAccentRipple = currentStep !== 3;
      updatePool(refs.segs.poolA, phase, 0.08, 0.90, 2.35, 2.75, Math.max(0, phase - 1.06), useAccentRipple);
      updatePool(refs.segs.poolB, phase, 3.85, 0.70, 8.12, 8.48, Math.max(0, phase - 4.62), useAccentRipple);

      // Alignment caliper line locks across the top of the completed stack to Peak rope top
      let calOp = 0;
      let calY = mapY(S0.peak);
      if (phase >= 0.98 && phase < 2.65) {
        calY = mapY(S0.peak);
        calOp = smoothstep(0.98, 1.15, phase) * (1 - smoothstep(2.35, 2.65, phase));
      } else if (phase >= 4.55 && phase < 8.40) {
        calY = mapY(S1.peak);
        calOp = smoothstep(4.55, 4.72, phase) * (1 - smoothstep(8.12, 8.40, phase));
      }
      setAttr(refs.segs.caliper, 'opacity', fmt(calOp));
      if (calOp > 0.005) {
        setAttr(refs.segs.caliper, 'transform', 'translate(0 ' + fmt(calY) + ')');
      }
    }

    // Equations: reveal values as inputs arrive on first pass, refresh via pulses on later loops
    const showLNum = tNow >= T_L_NUM_HIT;
    const showLDen = tNow >= T_L_DEN_HIT;
    const showLRes = tNow >= T_L_RES_POP;
    const showRNum = tNow >= T_R_NUM_HIT;
    const showRDen = tNow >= T_R_DEN_HIT;
    const showRRes = tNow >= T_R_RES_POP;

    setEquationValue(refs.eqLeftNum, S0.peak, tNow, T_L_NUM_HIT);
    setEquationValue(refs.eqLeftDen, S0.rms, tNow, T_L_DEN_HIT);
    setEquationValue(refs.eqLeftRes, S0.ratio, tNow, T_L_RES_POP);
    setEquationValue(refs.eqRightNum, S1.peak, tNow, T_R_NUM_HIT);
    setEquationValue(refs.eqRightDen, S1.rms, tNow, T_R_DEN_HIT);
    setEquationValue(refs.eqRightRes, S1.ratio, tNow, T_R_RES_POP);

    // Subtle equation pill and result ring arrival pulses
    const pLN = pulseFactor(phase, T_L_NUM_HIT, 0.34);
    const pLD = pulseFactor(phase, T_L_DEN_HIT, 0.34);
    const pLR = pulseFactor(phase, T_L_RES_POP, 0.42);
    const pRN = pulseFactor(phase, T_R_NUM_HIT, 0.34);
    const pRD = pulseFactor(phase, T_R_DEN_HIT, 0.34);
    const pRR = pulseFactor(phase, T_R_RES_POP, 0.42);

    setScaledAround(refs.eqLeftNumPill, POS_L_NUM.x, POS_L_NUM.y, 1 + 0.08 * pLN);
    setScaledAround(refs.eqLeftDenPill, POS_L_DEN.x, POS_L_DEN.y, 1 + 0.08 * pLD);
    setScaledAround(refs.eqLeftResRing, POS_L_RES.x, POS_L_RES.y, 1 + 0.09 * pLR);
    setScaledAround(refs.eqLeftRes, POS_L_RES.x, POS_L_RES.y, 1 + 0.07 * pLR);

    setScaledAround(refs.eqRightNumPill, POS_R_NUM.x, POS_R_NUM.y, 1 + 0.08 * pRN);
    setScaledAround(refs.eqRightDenPill, POS_R_DEN.x, POS_R_DEN.y, 1 + 0.08 * pRD);
    setScaledAround(refs.eqRightResRing, POS_R_RES.x, POS_R_RES.y, 1 + 0.09 * pRR);
    setScaledAround(refs.eqRightRes, POS_R_RES.x, POS_R_RES.y, 1 + 0.07 * pRR);

    // Dimmed pill tint before first arrival, solid once known
    setAttr(refs.eqLeftNumPill, 'opacity', showLNum ? 1 : 0.55);
    setAttr(refs.eqLeftDenPill, 'opacity', showLDen ? 1 : 0.55);
    setAttr(refs.eqLeftResRing, 'opacity', showLRes ? 1 : 0.55);
    setAttr(refs.eqRightNumPill, 'opacity', showRNum ? 1 : 0.55);
    setAttr(refs.eqRightDenPill, 'opacity', showRDen ? 1 : 0.55);
    setAttr(refs.eqRightResRing, 'opacity', showRRes ? 1 : 0.55);

    // Smooth halo highlight tracks whichever equation matches the current climb position
    let leftHaloOp = 0;
    let rightHaloOp = 0;
    if (phase < T_CLIMB_START) {
      leftHaloOp = showLNum ? 0.92 : 0.35;
      rightHaloOp = showRRes ? 0.25 : 0;
    } else if (phase < T_RMS_TOP) {
      const u = clamp01((phase - T_CLIMB_START) / (T_RMS_TOP - T_CLIMB_START));
      leftHaloOp = 0.92 - 0.57 * u;
      rightHaloOp = (showRRes ? 0.25 : 0) + (0.67 - (showRRes ? 0.25 : 0)) * u;
    } else if (phase < T_HOLD_END) {
      leftHaloOp = 0.35;
      rightHaloOp = showRNum ? 0.92 : 0.45;
    } else if (phase < T_RETURN_END) {
      const u = clamp01((phase - T_HOLD_END) / (T_RETURN_END - T_HOLD_END));
      leftHaloOp = 0.35 + 0.57 * u;
      rightHaloOp = 0.92 - 0.67 * u;
    } else {
      leftHaloOp = 0.92;
      rightHaloOp = showRRes ? 0.25 : 0;
    }
    setAttr(refs.eqLeftHalo, 'opacity', fmt(leftHaloOp));
    setAttr(refs.eqRightHalo, 'opacity', fmt(rightHaloOp));

    // Highlight active result ring stroke to tie it to the active state
    setAttr(refs.eqLeftResRing, 'stroke', leftHaloOp > 0.6 && showLRes && currentStep !== 3 ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
    setAttr(refs.eqRightResRing, 'stroke', rightHaloOp > 0.6 && showRRes && currentStep !== 3 ? 'var(--sk-accent)' : 'var(--sk-blue-line)');

    // Ratio pointer dial tracks instantaneous peak / rms smoothly (4 -> -60 deg, 2 -> -30 deg)
    const dialDeg = mapDialDeg(ratio);
    setAttr(refs.ratioPointer, 'transform', 'translate(' + DIAL_CX + ' ' + DIAL_CY + ') rotate(' + fmt(dialDeg) + ')');
    setAttr(refs.ratioPointerTip, 'fill', step3Blend > 0.25 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');

    // Step 3 downward sweep arc on the dial
    const sweepOp = step3Blend > 0.005
      ? step3Blend * (0.72 + 0.28 * Math.sin(tNow * 3.8))
      : 0;
    setAttr(refs.dialSweep, 'opacity', fmt(sweepOp));

    // Animated traveling tokens and step overlays inside flow-layer
    if (refs.flow) {
      updateToken(refs.flow.tokLNum, refs.flow.trailLNum, PATH_L_NUM, phase, T_L_NUM_GO, T_L_NUM_HIT);
      updateToken(refs.flow.tokLDen, refs.flow.trailLDen, PATH_L_DEN, phase, T_L_DEN_GO, T_L_DEN_HIT);
      updateToken(refs.flow.tokRNum, refs.flow.trailRNum, PATH_R_NUM, phase, T_R_NUM_GO, T_R_NUM_HIT);
      updateToken(refs.flow.tokRDen, refs.flow.trailRDen, PATH_R_DEN, phase, T_R_DEN_GO, T_R_DEN_HIT);

      // Step 2: Shared m/s^2 collar and inward-traveling unit dots on both ropes
      const collarOp = step2Blend > 0.005
        ? step2Blend * (0.70 + 0.30 * Math.sin(tNow * 3.4))
        : 0;
      setAttr(refs.flow.unitCollar, 'opacity', fmt(collarOp));

      const dotTravel = (tNow * 0.65) % 1;
      const dotEdgeFade = Math.sin(dotTravel * Math.PI);
      for (let i = 0; i < refs.flow.peakUnitDots.length; i += 1) {
        const d = refs.flow.peakUnitDots[i];
        const vis = step2Blend * smoothstep(d.v - 0.35, d.v + 0.05, peak);
        setAttr(d.notch, 'opacity', fmt(vis));
        setAttr(d.dot, 'opacity', fmt(vis * dotEdgeFade));
        if (vis > 0.005) {
          setAttr(d.dot, 'cx', fmt(X_PEAK_ROPE + (X_RULER_LEFT - 6 - X_PEAK_ROPE) * dotTravel));
        }
      }
      for (let i = 0; i < refs.flow.rmsUnitDots.length; i += 1) {
        const d = refs.flow.rmsUnitDots[i];
        const vis = step2Blend * smoothstep(d.v - 0.35, d.v + 0.05, rms);
        setAttr(d.notch, 'opacity', fmt(vis));
        setAttr(d.dot, 'opacity', fmt(vis * dotEdgeFade));
        if (vis > 0.005) {
          setAttr(d.dot, 'cx', fmt(X_RMS_ROPE + (X_RULER_RIGHT + 6 - X_RMS_ROPE) * dotTravel));
        }
      }

      // Step 3: Flow link from right equation (= 2) straight into the falling dial pivot
      setAttr(refs.flow.dialLinkGroup, 'opacity', fmt(step3Blend * 0.92));
      if (step3Blend > 0.005) {
        for (let i = 0; i < refs.flow.dialLinkDots.length; i += 1) {
          const u = ((tNow * 0.78) + i * 0.5) % 1;
          const pt = cubicPt(PATH_RES_TO_DIAL, easeInOutCubic(u));
          setAttr(refs.flow.dialLinkDots[i], 'cx', fmt(pt.x));
          setAttr(refs.flow.dialLinkDots[i], 'cy', fmt(pt.y));
          setAttr(refs.flow.dialLinkDots[i], 'opacity', fmt(Math.sin(u * Math.PI)));
        }
      }

      // Synchronized pulse rings at = 2 and dial tick 2 when pointer sits at ratio = 2
      const atTwo = step3Blend * smoothstep(2.25, 2.02, ratio);
      if (atTwo > 0.01) {
        const pu = (tNow * 0.9) % 1;
        const fade = (1 - pu) * atTwo;
        setAttr(refs.flow.dialTickPulse, 'r', fmt(10 + 18 * pu));
        setAttr(refs.flow.dialTickPulse, 'opacity', fmt(fade * 0.85));
        setAttr(refs.flow.resRightPulse, 'r', fmt(50 + 16 * pu));
        setAttr(refs.flow.resRightPulse, 'opacity', fmt(fade * 0.78));
      } else {
        setAttr(refs.flow.dialTickPulse, 'opacity', 0);
        setAttr(refs.flow.resRightPulse, 'opacity', 0);
      }
    }
  }

  function dispose() {
    refs = null;
    cache = new WeakMap();
    currentStep = 1;
  }

  Scene.register(ID, {
    setup,
    step,
    draw,
    dispose,
  });
})();

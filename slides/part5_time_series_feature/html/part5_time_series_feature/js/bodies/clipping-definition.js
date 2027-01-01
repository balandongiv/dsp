(function () {
  'use strict';

  var SLIDE_ID = 'clipping-definition';
  var SVG_NS = 'http://www.w3.org/2000/svg';

  // Exact scale from scene.svg.js coordinate map
  var Y_ZERO = 494;
  var PPU = 16; // px per (m/s²)
  var RAIL_MAX = 6;
  var RAIL_MIN = -6;
  var SCALE_TICKS = [10, 6, 0, -6, -10];

  // Exact teaching inputs from slide sentence p1; outputs calculated in code
  var INPUT_VALUES = [-8, 2, 9];
  var REST_X = [354, 474, 594];
  var TARGET_X = [1394, 1514, 1634];
  var TRAIN_SHIFT = TARGET_X[0] - REST_X[0]; // 1040 px

  // Press jaw & belt geometry
  var JAW_LEFT_X = 676;
  var JAW_RIGHT_X = 1244;
  var BELT_LEFT_X = 294;
  var BELT_RIGHT_X = 1776;
  var BELT_TOP_Y = 487;
  var BELT_BOTTOM_Y = 501;
  var TREAD_STEP = 36;
  var LEFT_PULLEY_R = 14;
  var RIGHT_PULLEY_R = 16;

  // Step 3 candidate amplitudes on ±10 scale demonstrating many-to-one clamping
  var EXTRA_SAMPLES = [
    {
      val: -7,
      startX: REST_X[0],
      targetX: TARGET_X[0],
      fanDx: -34,
      wave: 0,
      rideLabelX: 18,
      rideLabelY: 114,
      ridePlateW: 68,
      ridePlateY: -28,
      rideTextY: 9,
      fanPlateX: 1264,
      fanPlateY: 594,
      fanPlateW: 68,
      fanTextY: 631
    },
    {
      val: 7,
      startX: REST_X[2],
      targetX: TARGET_X[2],
      fanDx: -34,
      wave: 0,
      rideLabelX: -72,
      rideLabelY: -110,
      ridePlateW: 48,
      ridePlateY: -29,
      rideTextY: 8,
      fanPlateX: 1524,
      fanPlateY: 340,
      fanPlateW: 48,
      fanTextY: 377
    },
    {
      val: -10,
      startX: REST_X[0],
      targetX: TARGET_X[0],
      fanDx: 34,
      wave: 1,
      rideLabelX: 18,
      rideLabelY: 150,
      ridePlateW: 84,
      ridePlateY: -28,
      rideTextY: 9,
      fanPlateX: 1456,
      fanPlateY: 618,
      fanPlateW: 84,
      fanTextY: 655
    },
    {
      val: 10,
      startX: REST_X[2],
      targetX: TARGET_X[2],
      fanDx: 34,
      wave: 1,
      rideLabelX: -92,
      rideLabelY: -148,
      ridePlateW: 68,
      ridePlateY: -29,
      rideTextY: 8,
      fanPlateX: 1696,
      fanPlateY: 316,
      fanPlateW: 68,
      fanTextY: 353
    }
  ];

  // Rest label geometry matching SVG initial stem labels
  var DEP_LABEL_LAYOUT = [
    { tx: 22, ty: 138, plateY: -28, plateW: 68, textY: 9 },
    { tx: 20, ty: -34, plateY: -29, plateW: 44, textY: 8 },
    { tx: -69, ty: -142, plateY: -29, plateW: 44, textY: 8 }
  ];

  // Large 56 px output badge centers placed cleanly in the open bay opposite each stem
  var BADGE_LAYOUT = [
    { x: TARGET_X[0], y: 443, w: 92, h: 62 },
    { x: TARGET_X[1], y: 545, w: 68, h: 62 },
    { x: TARGET_X[2], y: 545, w: 68, h: 62 }
  ];

  // Cycle durations (6–10 s, finished state held >= 2.5 s)
  var CYCLE_1 = 8.0; // hold 4.10..7.15 (3.05 s)
  var CYCLE_2 = 9.0; // hold 5.20..8.35 (3.15 s)
  var CYCLE_3 = 9.6; // hold 5.85..8.95 (3.10 s)

  var RAD_TO_DEG = 180 / Math.PI;
  var OUTPUT_VALUES = INPUT_VALUES.map(clipValue);

  var currentStep = 1;
  var els = null;
  var attrCache = null;

  function clipValue(v) {
    return Math.max(RAIL_MIN, Math.min(RAIL_MAX, v));
  }

  function valToY(v) {
    return Y_ZERO - v * PPU;
  }

  function valToLocalY(v) {
    return -v * PPU;
  }

  function clamp01(u) {
    if (u <= 0) return 0;
    if (u >= 1) return 1;
    return u;
  }

  function smoothstep(u) {
    var c = clamp01(u);
    return c * c * (3 - 2 * c);
  }

  function easeInOutQuad(u) {
    var c = clamp01(u);
    return c < 0.5 ? 2 * c * c : 1 - Math.pow(-2 * c + 2, 2) / 2;
  }

  function easeOutCubic(u) {
    var c = clamp01(u);
    return 1 - Math.pow(1 - c, 3);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function fmtVal(v, plusSign) {
    if (v < 0) return '\u2212' + Math.abs(v);
    if (v > 0 && plusSign) return '+' + v;
    return String(v);
  }

  function fnum(n) {
    return String(Math.round(n * 100) / 100);
  }

  function makeEl(tag, attrs, parent) {
    var el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (var k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, String(attrs[k]));
        }
      }
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  function q(root, suffix) {
    return root.querySelector('#' + SLIDE_ID + '-' + suffix);
  }

  function setAttr(el, name, value) {
    if (!el) return;
    var s = String(value);
    var rec = attrCache.get(el);
    if (!rec) {
      rec = Object.create(null);
      attrCache.set(el, rec);
    }
    if (rec[name] === s) return;
    rec[name] = s;
    el.setAttribute(name, s);
  }

  function setText(el, value) {
    if (!el) return;
    var s = String(value);
    var rec = attrCache.get(el);
    if (!rec) {
      rec = Object.create(null);
      attrCache.set(el, rec);
    }
    if (rec.__text === s) return;
    rec.__text = s;
    el.textContent = s;
  }

  function buildBeltTreads(group) {
    if (!group) return;
    while (group.firstChild) group.removeChild(group.firstChild);
    var startX = BELT_LEFT_X - TREAD_STEP * 2;
    var endX = BELT_RIGHT_X + TREAD_STEP * 2;
    for (var x = startX; x <= endX; x += TREAD_STEP) {
      makeEl('rect', {
        x: x - 3,
        y: BELT_TOP_Y,
        width: 6,
        height: 4,
        rx: 1,
        fill: 'var(--sk-pale-border)',
        opacity: '0.8'
      }, group);
      makeEl('rect', {
        x: x - 3,
        y: BELT_BOTTOM_Y - 4,
        width: 6,
        height: 4,
        rx: 1,
        fill: 'var(--sk-pale-border)',
        opacity: '0.8'
      }, group);
    }
  }

  function buildYTicks(group) {
    if (!group) return;
    while (group.firstChild) group.removeChild(group.firstChild);
    var axisX = 268;
    for (var i = 0; i < SCALE_TICKS.length; i++) {
      var v = SCALE_TICKS[i];
      var y = valToY(v);
      var isMajor = (v === RAIL_MAX || v === RAIL_MIN || v === 0);
      makeEl('line', {
        x1: axisX - 12,
        y1: y,
        x2: axisX,
        y2: y,
        stroke: isMajor ? 'var(--sk-navy)' : 'var(--sk-blue-line)',
        'stroke-width': isMajor ? 3.5 : 3,
        'stroke-linecap': 'round'
      }, group);

      var txt = makeEl('text', {
        x: axisX - (Math.abs(v) === 10 ? 46 : 32),
        y: y + 13,
        'text-anchor': 'end',
        'font-family': 'inherit',
        'font-size': 40,
        'font-weight': 650,
        fill: 'var(--sk-navy)'
      }, group);
      txt.textContent = fmtVal(v, true);
    }
  }

  function buildSlotTicks(group) {
    if (!group) return;
    while (group.firstChild) group.removeChild(group.firstChild);
    var topY = valToY(10);
    var botY = valToY(-10);

    for (var i = 0; i < REST_X.length; i++) {
      var rx = REST_X[i];
      makeEl('line', {
        x1: rx,
        y1: topY,
        x2: rx,
        y2: botY,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
        'stroke-dasharray': '6 8',
        opacity: '0.42'
      }, group);
    }

    for (var j = 0; j < TARGET_X.length; j++) {
      var tx = TARGET_X[j];
      makeEl('line', {
        x1: tx,
        y1: topY,
        x2: tx,
        y2: botY,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
        'stroke-dasharray': '6 8',
        opacity: '0.72'
      }, group);
      makeEl('line', {
        x1: tx,
        y1: BELT_TOP_Y - 8,
        x2: tx,
        y2: BELT_TOP_Y,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 2.5,
        'stroke-linecap': 'round'
      }, group);
      makeEl('line', {
        x1: tx,
        y1: BELT_BOTTOM_Y,
        x2: tx,
        y2: BELT_BOTTOM_Y + 8,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 2.5,
        'stroke-linecap': 'round'
      }, group);
      makeEl('circle', {
        cx: tx,
        cy: Y_ZERO,
        r: 3.5,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2
      }, group);
    }
  }

  function buildDepartureGhosts(parent) {
    var ghosts = [];
    for (var i = 0; i < INPUT_VALUES.length; i++) {
      var v = INPUT_VALUES[i];
      var ly = valToLocalY(v);
      var lay = DEP_LABEL_LAYOUT[i];
      var g = makeEl('g', {
        transform: 'translate(' + REST_X[i] + ' ' + Y_ZERO + ')',
        opacity: '0'
      }, parent);

      makeEl('line', {
        x1: 0,
        y1: 0,
        x2: 0,
        y2: ly,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 4,
        'stroke-dasharray': '7 6',
        'stroke-linecap': 'round'
      }, g);
      makeEl('rect', {
        x: -7,
        y: -5,
        width: 14,
        height: 10,
        rx: 2,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2
      }, g);
      makeEl('circle', {
        cx: 0,
        cy: ly,
        r: 8,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 2.5,
        'stroke-dasharray': '4 3'
      }, g);

      var lg = makeEl('g', {
        transform: 'translate(' + lay.tx + ' ' + lay.ty + ')'
      }, g);
      makeEl('rect', {
        x: 0,
        y: lay.plateY,
        width: lay.plateW,
        height: 46,
        rx: 8,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2
      }, lg);
      var txt = makeEl('text', {
        x: lay.plateW / 2,
        y: lay.textY,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': 40,
        'font-weight': 650,
        fill: 'var(--sk-blue-line)'
      }, lg);
      txt.textContent = fmtVal(v, false);
      ghosts.push(g);
    }
    return ghosts;
  }

  function buildFannedGhostsAndRipples(parent) {
    var ripples = {
      lower: makeEl('circle', {
        cx: TARGET_X[0],
        cy: valToY(RAIL_MIN),
        r: 10,
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': 3.5,
        opacity: '0'
      }, parent),
      upper: makeEl('circle', {
        cx: TARGET_X[2],
        cy: valToY(RAIL_MAX),
        r: 10,
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': 3.5,
        opacity: '0'
      }, parent)
    };

    var fans = [];
    for (var i = 0; i < EXTRA_SAMPLES.length; i++) {
      var spec = EXTRA_SAMPLES[i];
      var clipY = valToY(clipValue(spec.val));
      var origY = valToY(spec.val);
      var ringX = spec.targetX + spec.fanDx;

      var g = makeEl('g', { opacity: '0' }, parent);
      var line = makeEl('line', {
        x1: ringX,
        y1: origY,
        x2: spec.targetX,
        y2: clipY,
        stroke: 'var(--sk-accent)',
        'stroke-width': 3.5,
        'stroke-dasharray': '6 5',
        'stroke-linecap': 'round'
      }, g);
      var ring = makeEl('circle', {
        cx: ringX,
        cy: origY,
        r: 7.5,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-accent)',
        'stroke-width': 3,
        'stroke-dasharray': '4 3'
      }, g);
      makeEl('rect', {
        x: spec.fanPlateX,
        y: spec.fanPlateY,
        width: spec.fanPlateW,
        height: 46,
        rx: 8,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2
      }, g);
      var txt = makeEl('text', {
        x: spec.fanPlateX + spec.fanPlateW / 2,
        y: spec.fanTextY,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': 40,
        'font-weight': 650,
        fill: 'var(--sk-navy)'
      }, g);
      txt.textContent = fmtVal(spec.val, false);

      fans.push({ g: g, line: line, ring: ring, spec: spec });
    }

    return { ripples: ripples, fans: fans };
  }

  function buildTravelingExtraStems(parent) {
    var list = [];
    for (var i = 0; i < EXTRA_SAMPLES.length; i++) {
      var spec = EXTRA_SAMPLES[i];
      var origLY = valToLocalY(spec.val);
      var isNeg = spec.val < 0;
      var g = makeEl('g', {
        transform: 'translate(' + spec.startX + ' ' + Y_ZERO + ')',
        opacity: '0'
      }, parent);

      var ghostLine = makeEl('line', {
        x1: 0,
        y1: origLY,
        x2: 0,
        y2: origLY,
        stroke: 'var(--sk-accent)',
        'stroke-width': 3.5,
        'stroke-dasharray': '6 6',
        opacity: '0'
      }, g);
      var ghostTip = makeEl('circle', {
        cx: 0,
        cy: origLY,
        r: 8,
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': 2.5,
        'stroke-dasharray': '4 3',
        opacity: '0'
      }, g);
      var shaft = makeEl('rect', {
        x: -4,
        y: isNeg ? 0 : origLY,
        width: 8,
        height: Math.abs(origLY),
        rx: 3,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2
      }, g);
      makeEl('rect', {
        x: -9,
        y: -7,
        width: 18,
        height: 14,
        rx: 3,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5
      }, g);
      var tip = makeEl('circle', {
        cx: 0,
        cy: origLY,
        r: 8.5,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3
      }, g);
      var core = makeEl('circle', {
        cx: 0,
        cy: origLY,
        r: 3,
        fill: 'var(--sk-card)'
      }, g);

      var lg = makeEl('g', {
        transform: 'translate(' + spec.rideLabelX + ' ' + spec.rideLabelY + ')'
      }, g);
      makeEl('rect', {
        x: 0,
        y: spec.ridePlateY,
        width: spec.ridePlateW,
        height: 46,
        rx: 8,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2
      }, lg);
      var txt = makeEl('text', {
        x: spec.ridePlateW / 2,
        y: spec.rideTextY,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': 40,
        'font-weight': 650,
        fill: 'var(--sk-navy)'
      }, lg);
      txt.textContent = fmtVal(spec.val, false);

      list.push({
        spec: spec,
        g: g,
        ghostLine: ghostLine,
        ghostTip: ghostTip,
        shaft: shaft,
        tip: tip,
        core: core,
        label: lg
      });
    }
    return list;
  }

  function buildOutputBadges(parent) {
    var badges = [];
    for (var i = 0; i < BADGE_LAYOUT.length; i++) {
      var b = BADGE_LAYOUT[i];
      var g = makeEl('g', {
        transform: 'translate(' + b.x + ' ' + b.y + ')'
      }, parent);
      var plate = makeEl('rect', {
        x: -b.w / 2,
        y: -b.h / 2,
        width: b.w,
        height: b.h,
        rx: 12,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 3
      }, g);
      var text = makeEl('text', {
        x: 0,
        y: 19,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-size': 56,
        'font-weight': 650,
        fill: 'var(--sk-navy)'
      }, g);
      text.textContent = '\u2013';
      badges.push({ g: g, plate: plate, text: text });
    }
    return badges;
  }

  function computeStemRender(stemEl, state, dashFlow) {
    var origVal = state.val;
    var clippedVal = clipValue(origVal);
    var isClipped = Math.abs(origVal - clippedVal) > 0.001;
    var clampP = clamp01(state.clampP || 0);
    var curVal = lerp(origVal, clippedVal, clampP);
    var curLY = valToLocalY(curVal);
    var origLY = valToLocalY(origVal);

    setAttr(stemEl.g, 'transform', 'translate(' + fnum(state.x) + ' ' + Y_ZERO + ')');
    setAttr(stemEl.g, 'opacity', fnum(state.opacity));

    if (curLY >= 0) {
      setAttr(stemEl.shaft, 'y', 0);
      setAttr(stemEl.shaft, 'height', fnum(curLY));
    } else {
      setAttr(stemEl.shaft, 'y', fnum(curLY));
      setAttr(stemEl.shaft, 'height', fnum(-curLY));
    }
    setAttr(stemEl.tip, 'cy', fnum(curLY));
    if (stemEl.core) setAttr(stemEl.core, 'cy', fnum(curLY));

    var activeAccent = state.accent === true;
    var shaftColor = state.shaftAccent ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
    var tipColor = activeAccent ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
    setAttr(stemEl.shaft, 'fill', shaftColor);
    setAttr(stemEl.tip, 'fill', tipColor);

    var showGhost = isClipped && clampP > 0.02 && state.ghostOpacity > 0.01;
    if (showGhost) {
      var ghostColor = state.ghostCalm ? 'var(--sk-blue-line)' : 'var(--sk-accent)';
      setAttr(stemEl.ghostLine, 'y1', fnum(curLY));
      setAttr(stemEl.ghostLine, 'y2', fnum(origLY));
      setAttr(stemEl.ghostLine, 'stroke', ghostColor);
      setAttr(stemEl.ghostLine, 'opacity', fnum(state.ghostOpacity));
      setAttr(stemEl.ghostLine, 'stroke-dashoffset', fnum(dashFlow));

      setAttr(stemEl.ghostTip, 'cy', fnum(origLY));
      setAttr(stemEl.ghostTip, 'stroke', ghostColor);
      setAttr(stemEl.ghostTip, 'opacity', fnum(state.ghostOpacity));
      if (state.ghostPulseR !== undefined) {
        setAttr(stemEl.ghostTip, 'r', fnum(state.ghostPulseR));
      }
    } else {
      setAttr(stemEl.ghostLine, 'opacity', 0);
      setAttr(stemEl.ghostTip, 'opacity', 0);
    }

    if (stemEl.label) {
      setAttr(stemEl.label, 'opacity', fnum(state.labelOpacity));
    }
  }

  function clampProgressFromX(x, startX, endX) {
    return smoothstep((x - startX) / (endX - startX));
  }

  function updateBadge(badge, shown, val, strokeColor, strokeWidth, alpha) {
    setAttr(badge.g, 'opacity', fnum(alpha === undefined ? 1 : alpha));
    if (shown) {
      setText(badge.text, fmtVal(val, false));
      setAttr(badge.text, 'fill', 'var(--sk-navy)');
      setAttr(badge.plate, 'stroke', strokeColor);
      setAttr(badge.plate, 'stroke-width', fnum(strokeWidth));
    } else {
      setText(badge.text, '\u2013');
      setAttr(badge.text, 'fill', 'var(--sk-blue-line)');
      setAttr(badge.plate, 'stroke', 'var(--sk-pale-border)');
      setAttr(badge.plate, 'stroke-width', 3);
    }
  }

  function updateRipple(circle, progress, maxR, baseStroke, baseOpacity) {
    if (progress <= 0 || progress >= 1) {
      setAttr(circle, 'opacity', 0);
      return;
    }
    var r = lerp(10, maxR, easeOutCubic(progress));
    var op = (1 - progress) * baseOpacity;
    setAttr(circle, 'r', fnum(r));
    setAttr(circle, 'stroke-width', fnum(baseStroke));
    setAttr(circle, 'opacity', fnum(op));
  }

  // Pure step evaluators: every visual property is derived solely from (tau, t)
  function evalStep1(tau, t) {
    var cycleIdx = Math.floor(tau / CYCLE_1);
    var u = tau - cycleIdx * CYCLE_1;
    var dashFlow = (t * 34) % 12;

    var x0 = REST_X[0];
    var op0 = 1;
    var clamp0 = 0;
    var beltLocal = 0;
    var lowerShoeOp = 0;
    var lowerKick = 0;
    var outShown = false;
    var outAlpha = 1;
    var dep0Op = 0;
    var accent0 = true;
    var shaftAccent0 = false;
    var ghostOp0 = 0;

    if (u < 0.45) {
      // Opening beat: show the first input alone (−8)
      x0 = REST_X[0];
      clamp0 = 0;
      beltLocal = 0;
      op0 = cycleIdx === 0 ? 1 : lerp(0.85, 1, u / 0.45);
      lowerShoeOp = 0.22 + 0.1 * Math.sin(t * 3.4);
    } else if (u < 1.85) {
      // Approach press entry chamfer (662 leaves front edge of r=10 tip approaching 676)
      var p1 = easeInOutQuad((u - 0.45) / 1.40);
      x0 = lerp(REST_X[0], 662, p1);
      beltLocal = x0 - REST_X[0];
      lowerShoeOp = lerp(0.28, 0.55, p1);
      dep0Op = smoothstep((x0 - (REST_X[0] + 18)) / 70) * 0.65;
    } else if (u < 2.65) {
      // Slow readable clamp against the lower rail chamfer (x = 662 → 686)
      var p2 = (u - 1.85) / 0.80;
      x0 = lerp(662, 686, smoothstep(p2));
      beltLocal = x0 - REST_X[0];
      clamp0 = smoothstep(p2);
      lowerShoeOp = lerp(0.55, 0.96, clamp0);
      lowerKick = Math.sin(clamp0 * Math.PI) * 2.2;
      shaftAccent0 = true;
      ghostOp0 = smoothstep(p2 * 1.4) * 0.95;
      dep0Op = 0.65;
    } else if (u < 4.10) {
      // Ride clamped flush on lower jaw face (y = 590) into output slot 0 (1394)
      var p3 = easeInOutQuad((u - 2.65) / 1.45);
      x0 = lerp(686, TARGET_X[0], p3);
      beltLocal = x0 - REST_X[0];
      clamp0 = 1;
      lowerShoeOp = x0 <= JAW_RIGHT_X ? 0.92 : lerp(0.92, 0.52, (x0 - JAW_RIGHT_X) / 150);
      shaftAccent0 = x0 < 980;
      ghostOp0 = 0.92;
      dep0Op = 0.65;
      outShown = x0 > JAW_RIGHT_X;
    } else if (u < 7.15) {
      // Hold finished state for 3.05 s so students can inspect −8 → −6
      x0 = TARGET_X[0];
      beltLocal = TRAIN_SHIFT;
      clamp0 = 1;
      lowerShoeOp = 0.42 + 0.16 * Math.sin(t * 2.9);
      ghostOp0 = 0.9;
      dep0Op = 0.65;
      outShown = true;
    } else if (u < 7.55) {
      // Smooth forward fade-out (+40 px brings cycle belt distance to 1080 = 30 * 36)
      var p4 = (u - 7.15) / 0.40;
      x0 = TARGET_X[0] + p4 * 40;
      beltLocal = TRAIN_SHIFT + p4 * 40;
      clamp0 = 1;
      op0 = 1 - smoothstep(p4);
      lowerShoeOp = lerp(0.42, 0.18, p4);
      ghostOp0 = 0.9 * (1 - smoothstep(p4));
      dep0Op = 0.65 * (1 - smoothstep(p4));
      outShown = true;
      outAlpha = 1 - smoothstep(p4);
    } else {
      // Smooth fade-in back at input rest x = 354 for seamless loop
      var p5 = (u - 7.55) / 0.45;
      x0 = REST_X[0];
      beltLocal = 1080;
      clamp0 = 0;
      op0 = smoothstep(p5) * 0.85;
      lowerShoeOp = lerp(0.18, 0.22, p5);
      outShown = false;
      outAlpha = smoothstep(p5);
    }

    var lbl0 = x0 < 590 ? 1 : clamp01(1 - (x0 - 590) / 55);

    return {
      beltPos: cycleIdx * 1080 + beltLocal,
      upperShoeOp: 0,
      lowerShoeOp: lowerShoeOp,
      upperKick: 0,
      lowerKick: lowerKick,
      dashFlow: dashFlow,
      stems: [
        {
          val: INPUT_VALUES[0],
          x: x0,
          clampP: clamp0,
          opacity: op0,
          accent: accent0,
          shaftAccent: shaftAccent0,
          ghostOpacity: ghostOp0,
          ghostCalm: false,
          ghostPulseR: 9 + 0.9 * Math.sin(t * 3.8),
          labelOpacity: lbl0 * op0
        },
        {
          val: INPUT_VALUES[1],
          x: REST_X[1],
          clampP: 0,
          opacity: 0,
          accent: false,
          shaftAccent: false,
          ghostOpacity: 0,
          labelOpacity: 1
        },
        {
          val: INPUT_VALUES[2],
          x: REST_X[2],
          clampP: 0,
          opacity: 0,
          accent: false,
          shaftAccent: false,
          ghostOpacity: 0,
          labelOpacity: 1
        }
      ],
      depOp: [dep0Op, 0, 0],
      badges: [
        { shown: outShown, val: OUTPUT_VALUES[0], stroke: 'var(--sk-accent)', strokeW: 4, alpha: outAlpha },
        { shown: false, val: OUTPUT_VALUES[1], stroke: 'var(--sk-pale-border)', strokeW: 3, alpha: 1 },
        { shown: false, val: OUTPUT_VALUES[2], stroke: 'var(--sk-pale-border)', strokeW: 3, alpha: 1 }
      ],
      extrasActive: false,
      fansOp: [0, 0, 0, 0],
      rippleLowerP: -1,
      rippleUpperP: -1
    };
  }

  function evalStep2(tau, t) {
    var cycleIdx = Math.floor(tau / CYCLE_2);
    var u = tau - cycleIdx * CYCLE_2;
    var dashFlow = (t * 34) % 12;

    // Stem 0 remains finished and clamped at slot 0 (−6) with calm blue styling
    var x1 = REST_X[1];
    var op1 = 1;
    var dep1Op = 0;
    var out1Shown = false;
    var out1Alpha = 1;

    var x2 = REST_X[2];
    var op2 = 0.42;
    var clamp2 = 0;
    var dep2Op = 0;
    var out2Shown = false;
    var out2Alpha = 1;
    var accent2 = false;
    var shaftAccent2 = false;
    var ghostOp2 = 0;

    var upperShoeOp = 0;
    var upperKick = 0;
    var beltLocal = 0;

    if (u < 0.20) {
      x1 = REST_X[1];
      x2 = REST_X[2];
      op2 = 0.42;
    } else if (u < 2.05) {
      // Middle stem (2) glides straight through the opening untouched
      var p1 = easeInOutQuad((u - 0.20) / 1.85);
      x1 = lerp(REST_X[1], TARGET_X[1], p1);
      beltLocal = x1 - REST_X[1];
      dep1Op = smoothstep((x1 - (REST_X[1] + 18)) / 70) * 0.65;
      out1Shown = x1 > JAW_RIGHT_X;
      op2 = 0.36;
    } else if (u < 2.25) {
      x1 = TARGET_X[1];
      beltLocal = TRAIN_SHIFT;
      dep1Op = 0.65;
      out1Shown = true;
      op2 = lerp(0.36, 1, (u - 2.05) / 0.20);
    } else if (u < 3.10) {
      // Positive stem (9) approaches upper jaw chamfer
      var p2 = easeInOutQuad((u - 2.25) / 0.85);
      x1 = TARGET_X[1];
      dep1Op = 0.65;
      out1Shown = true;
      x2 = lerp(REST_X[2], 662, p2);
      op2 = 1;
      beltLocal = TRAIN_SHIFT + (x2 - REST_X[2]);
      dep2Op = smoothstep((x2 - (REST_X[2] + 12)) / 50) * 0.65;
      accent2 = true;
      upperShoeOp = lerp(0.22, 0.56, p2);
    } else if (u < 3.90) {
      // Slow readable clamp against upper rail chamfer (x = 662 → 686)
      var p3 = (u - 3.10) / 0.80;
      x1 = TARGET_X[1];
      dep1Op = 0.65;
      out1Shown = true;
      x2 = lerp(662, 686, smoothstep(p3));
      op2 = 1;
      beltLocal = TRAIN_SHIFT + (x2 - REST_X[2]);
      clamp2 = smoothstep(p3);
      dep2Op = 0.65;
      accent2 = true;
      shaftAccent2 = true;
      ghostOp2 = smoothstep(p3 * 1.4) * 0.95;
      upperShoeOp = lerp(0.56, 0.96, clamp2);
      upperKick = -Math.sin(clamp2 * Math.PI) * 2.2;
    } else if (u < 5.20) {
      // Ride clamped along upper jaw face (y = 398) into output slot 2 (1634)
      var p4 = easeInOutQuad((u - 3.90) / 1.30);
      x1 = TARGET_X[1];
      dep1Op = 0.65;
      out1Shown = true;
      x2 = lerp(686, TARGET_X[2], p4);
      op2 = 1;
      beltLocal = TRAIN_SHIFT + (x2 - REST_X[2]);
      clamp2 = 1;
      dep2Op = 0.65;
      accent2 = true;
      shaftAccent2 = x2 < 980;
      ghostOp2 = 0.92;
      upperShoeOp = x2 <= JAW_RIGHT_X ? 0.92 : lerp(0.92, 0.52, (x2 - JAW_RIGHT_X) / 150);
      out2Shown = x2 > JAW_RIGHT_X;
    } else if (u < 8.35) {
      // Hold finished state for 3.15 s so all three mappings (−8→−6, 2→2, 9→6) are clear
      x1 = TARGET_X[1];
      dep1Op = 0.65;
      out1Shown = true;
      x2 = TARGET_X[2];
      op2 = 1;
      beltLocal = TRAIN_SHIFT * 2;
      clamp2 = 1;
      dep2Op = 0.65;
      accent2 = true;
      ghostOp2 = 0.9;
      upperShoeOp = 0.42 + 0.16 * Math.sin(t * 2.9);
      out2Shown = true;
    } else if (u < 8.70) {
      // Smooth forward fade-out (+44 px makes cycle belt distance 2124 = 59 * 36)
      var p5 = (u - 8.35) / 0.35;
      var fadeOut = 1 - smoothstep(p5);
      x1 = TARGET_X[1] + p5 * 44;
      x2 = TARGET_X[2] + p5 * 44;
      op1 = fadeOut;
      op2 = fadeOut;
      beltLocal = TRAIN_SHIFT * 2 + p5 * 44;
      clamp2 = 1;
      dep1Op = 0.65 * fadeOut;
      dep2Op = 0.65 * fadeOut;
      out1Shown = true;
      out2Shown = true;
      out1Alpha = fadeOut;
      out2Alpha = fadeOut;
      accent2 = true;
      ghostOp2 = 0.9 * fadeOut;
      upperShoeOp = lerp(0.42, 0.1, p5);
    } else {
      // Smooth fade back in at input rest positions (stem 2 returns to 0.42 matching u=0)
      var p6 = (u - 8.70) / 0.30;
      var fadeIn = smoothstep(p6);
      x1 = REST_X[1];
      x2 = REST_X[2];
      op1 = fadeIn;
      op2 = fadeIn * 0.42;
      beltLocal = 2124;
      out1Shown = false;
      out2Shown = false;
      out1Alpha = fadeIn;
      out2Alpha = fadeIn;
      upperShoeOp = lerp(0.1, 0, p6);
    }

    var lbl1 = x1 < 590 ? 1 : clamp01(1 - (x1 - 590) / 55);
    var lbl2 = x2 < 606 ? 1 : clamp01(1 - (x2 - 606) / 44);

    return {
      beltPos: cycleIdx * 2124 + beltLocal,
      upperShoeOp: upperShoeOp,
      lowerShoeOp: 0,
      upperKick: upperKick,
      lowerKick: 0,
      dashFlow: dashFlow,
      stems: [
        {
          val: INPUT_VALUES[0],
          x: TARGET_X[0],
          clampP: 1,
          opacity: 1,
          accent: false,
          shaftAccent: false,
          ghostOpacity: 0.55,
          ghostCalm: true,
          ghostPulseR: 8.5,
          labelOpacity: 0
        },
        {
          val: INPUT_VALUES[1],
          x: x1,
          clampP: 0,
          opacity: op1,
          accent: false,
          shaftAccent: false,
          ghostOpacity: 0,
          labelOpacity: lbl1 * op1
        },
        {
          val: INPUT_VALUES[2],
          x: x2,
          clampP: clamp2,
          opacity: op2,
          accent: accent2,
          shaftAccent: shaftAccent2,
          ghostOpacity: ghostOp2,
          ghostCalm: false,
          ghostPulseR: 9 + 0.9 * Math.sin(t * 3.8 + 1.1),
          labelOpacity: lbl2 * op2
        }
      ],
      depOp: [0.65, dep1Op, dep2Op],
      badges: [
        { shown: true, val: OUTPUT_VALUES[0], stroke: 'var(--sk-navy)', strokeW: 3, alpha: 1 },
        {
          shown: out1Shown,
          val: OUTPUT_VALUES[1],
          stroke: u < 2.25 ? 'var(--sk-blue-line)' : 'var(--sk-navy)',
          strokeW: u < 2.25 ? 4 : 3,
          alpha: out1Alpha
        },
        {
          shown: out2Shown,
          val: OUTPUT_VALUES[2],
          stroke: 'var(--sk-accent)',
          strokeW: 4,
          alpha: out2Alpha
        }
      ],
      extrasActive: false,
      fansOp: [0, 0, 0, 0],
      rippleLowerP: -1,
      rippleUpperP: -1
    };
  }

  function evalStep3(tau, t) {
    var cycleIdx = Math.floor(tau / CYCLE_3);
    var u = tau - cycleIdx * CYCLE_3;
    var dashFlow = (t * 34) % 12;

    // Rigid train shift for primary stems (−8, 2, 9)
    var trainShift = 0;
    var beltLocal = 0;
    var trainOp = 1;
    var badgeAlpha = 1;
    var resetPhase = false;

    if (u < 0.15) {
      trainShift = 0;
      beltLocal = 0;
    } else if (u < 2.55) {
      trainShift = easeInOutQuad((u - 0.15) / 2.40) * TRAIN_SHIFT;
      beltLocal = trainShift;
    } else if (u < 8.95) {
      trainShift = TRAIN_SHIFT;
      beltLocal = TRAIN_SHIFT;
    } else if (u < 9.30) {
      var pFadeOut = (u - 8.95) / 0.35;
      trainShift = TRAIN_SHIFT + pFadeOut * 48;
      trainOp = 1 - smoothstep(pFadeOut);
      badgeAlpha = trainOp;
      resetPhase = true;
      beltLocal = TRAIN_SHIFT * 3 + pFadeOut * 48;
    } else {
      var pFadeIn = (u - 9.30) / 0.30;
      trainShift = 0;
      trainOp = smoothstep(pFadeIn);
      badgeAlpha = trainOp;
      beltLocal = 3168; // 3 * 1040 + 48 = 88 * 36 exact multiple
    }

    // Extra wave 1 (−7, +7): 2.65..4.25 s; extra wave 2 (−10, +10): 4.30..5.85 s
    var wave1Shift = 0;
    var wave2Shift = 0;
    var wave1Active = u >= 2.65 && u < 4.25;
    var wave2Active = u >= 4.30 && u < 5.85;

    if (u >= 2.65 && u < 4.25) {
      wave1Shift = easeInOutQuad((u - 2.65) / 1.60) * TRAIN_SHIFT;
      beltLocal = TRAIN_SHIFT + wave1Shift;
    } else if (u >= 4.25 && u < 4.30) {
      wave1Shift = TRAIN_SHIFT;
      beltLocal = TRAIN_SHIFT * 2;
    } else if (u >= 4.30 && u < 5.85) {
      wave2Shift = easeInOutQuad((u - 4.30) / 1.55) * TRAIN_SHIFT;
      beltLocal = TRAIN_SHIFT * 2 + wave2Shift;
    } else if (u >= 5.85 && u < 8.95) {
      beltLocal = TRAIN_SHIFT * 3;
    }

    var x0 = REST_X[0] + trainShift;
    var x1 = REST_X[1] + trainShift;
    var x2 = REST_X[2] + trainShift;

    var clamp0 = resetPhase ? (u < 9.30 ? 1 : 0) : clampProgressFromX(x0, 648, 690);
    var clamp2 = resetPhase ? (u < 9.30 ? 1 : 0) : clampProgressFromX(x2, 648, 690);

    var lbl0 = x0 < 590 ? 1 : clamp01(1 - (x0 - 590) / 52);
    var lbl1 = x1 < 590 ? 1 : clamp01(1 - (x1 - 590) / 52);
    var lbl2 = x2 < 606 ? 1 : clamp01(1 - (x2 - 606) / 42);

    var depDim = (wave1Active || wave2Active) ? 0.28 : 0.60;
    var dep0Op = (u < 9.30 ? smoothstep((x0 - (REST_X[0] + 18)) / 65) : 0) * depDim * (resetPhase ? trainOp : 1);
    var dep1Op = (u < 9.30 ? smoothstep((x1 - (REST_X[1] + 18)) / 65) : 0) * depDim * (resetPhase ? trainOp : 1);
    var dep2Op = (u < 9.30 ? smoothstep((x2 - (REST_X[2] + 18)) / 65) : 0) * depDim * (resetPhase ? trainOp : 1);

    // Extra traveling stems state
    var extraStates = [];
    var extraLowerClampKick = 0;
    var extraUpperClampKick = 0;
    var extraLowerShoe = 0;
    var extraUpperShoe = 0;

    for (var i = 0; i < EXTRA_SAMPLES.length; i++) {
      var spec = EXTRA_SAMPLES[i];
      var active = spec.wave === 0 ? wave1Active : wave2Active;
      var sh = spec.wave === 0 ? wave1Shift : wave2Shift;
      var sx = spec.startX + sh;
      var cl = active ? clampProgressFromX(sx, 648, 690) : 0;
      var op = 0;
      if (active) {
        var fadeStart = spec.targetX - 115;
        op = sx < fadeStart ? 1 : clamp01(1 - (sx - fadeStart) / 115);
      }
      var lOp = sx < 600 ? 1 : clamp01(1 - (sx - 600) / 45);
      if (active && sx >= 648 && sx <= JAW_RIGHT_X) {
        if (spec.val < 0) {
          extraLowerShoe = Math.max(extraLowerShoe, 0.92);
          extraLowerClampKick = Math.max(extraLowerClampKick, Math.sin(cl * Math.PI) * 2.0);
        } else {
          extraUpperShoe = Math.max(extraUpperShoe, 0.92);
          extraUpperClampKick = Math.max(extraUpperClampKick, Math.sin(cl * Math.PI) * 2.0);
        }
      }
      extraStates.push({
        x: sx,
        clampP: cl,
        opacity: op,
        labelOpacity: lOp * op,
        accent: cl > 0.05,
        ghostOpacity: active ? cl * 0.85 * op : 0
      });
    }

    // Jaw shoes & kicks
    var primaryLowerShoe = (!resetPhase && x0 >= 648 && x0 <= JAW_RIGHT_X) ? 0.92 : 0;
    var primaryUpperShoe = (!resetPhase && x2 >= 648 && x2 <= JAW_RIGHT_X) ? 0.92 : 0;
    var holdBreathLower = (u >= 5.85 && u < 8.95) ? 0.36 + 0.14 * Math.sin(t * 2.6) : 0.20;
    var holdBreathUpper = (u >= 5.85 && u < 8.95) ? 0.36 + 0.14 * Math.sin(t * 2.6 + 1.4) : 0.20;

    var lowerShoeOp = Math.max(primaryLowerShoe, extraLowerShoe, resetPhase ? lerp(0.36, 0, (u - 8.95) / 0.65) : (u >= 2.55 ? holdBreathLower : 0.16));
    var upperShoeOp = Math.max(primaryUpperShoe, extraUpperShoe, resetPhase ? lerp(0.36, 0, (u - 8.95) / 0.65) : (u >= 2.55 ? holdBreathUpper : 0.16));
    var lowerKick = Math.max(resetPhase ? 0 : Math.sin(clamp0 * Math.PI) * 2.2, extraLowerClampKick);
    var upperKick = -Math.max(resetPhase ? 0 : Math.sin(clamp2 * Math.PI) * 2.2, extraUpperClampKick);

    // Fanned ghost convergence panels fade in right as each wave merges onto ±6
    var fanFadeOut = u >= 8.95 ? (u < 9.30 ? 1 - smoothstep((u - 8.95) / 0.35) : 0) : 1;
    var fanW1 = u >= 4.10 ? smoothstep((u - 4.10) / 0.28) * fanFadeOut : 0;
    var fanW2 = u >= 5.70 ? smoothstep((u - 5.70) / 0.28) * fanFadeOut : 0;

    // Ripple rings mark convergence onto shared outputs (4.22 s, 5.82 s, plus calm independent hold pulses)
    var rippleLowerP = -1;
    var rippleUpperP = -1;
    if (u >= 4.18 && u < 4.83) {
      rippleLowerP = (u - 4.18) / 0.65;
      rippleUpperP = (u - 4.18) / 0.65;
    } else if (u >= 5.78 && u < 6.43) {
      rippleLowerP = (u - 5.78) / 0.65;
      rippleUpperP = (u - 5.78) / 0.65;
    } else if (u >= 6.43 && u < 8.95) {
      rippleLowerP = ((t * 0.55) % 1);
      rippleUpperP = ((t * 0.55 + 0.45) % 1);
    }

    var badge0Shown = u < 9.30 && x0 > JAW_RIGHT_X;
    var badge1Shown = u < 9.30 && x1 > JAW_RIGHT_X;
    var badge2Shown = u < 9.30 && x2 > JAW_RIGHT_X;

    // Brief accent border pulse on badges 0 and 2 right as extra waves merge onto same output
    var mergePulse = 0;
    if (u >= 4.15 && u < 4.65) mergePulse = Math.sin(((u - 4.15) / 0.50) * Math.PI);
    else if (u >= 5.75 && u < 6.25) mergePulse = Math.sin(((u - 5.75) / 0.50) * Math.PI);

    return {
      beltPos: cycleIdx * 3168 + beltLocal,
      upperShoeOp: upperShoeOp,
      lowerShoeOp: lowerShoeOp,
      upperKick: upperKick,
      lowerKick: lowerKick,
      dashFlow: dashFlow,
      stems: [
        {
          val: INPUT_VALUES[0],
          x: x0,
          clampP: clamp0,
          opacity: trainOp,
          accent: clamp0 > 0.05,
          shaftAccent: x0 >= 648 && x0 <= 900,
          ghostOpacity: clamp0 * 0.9 * trainOp,
          ghostCalm: false,
          ghostPulseR: 8.5 + 0.7 * Math.sin(t * 3.5),
          labelOpacity: lbl0 * trainOp
        },
        {
          val: INPUT_VALUES[1],
          x: x1,
          clampP: 0,
          opacity: trainOp,
          accent: false,
          shaftAccent: false,
          ghostOpacity: 0,
          labelOpacity: lbl1 * trainOp
        },
        {
          val: INPUT_VALUES[2],
          x: x2,
          clampP: clamp2,
          opacity: trainOp,
          accent: clamp2 > 0.05,
          shaftAccent: x2 >= 648 && x2 <= 900,
          ghostOpacity: clamp2 * 0.9 * trainOp,
          ghostCalm: false,
          ghostPulseR: 8.5 + 0.7 * Math.sin(t * 3.5 + 1.4),
          labelOpacity: lbl2 * trainOp
        }
      ],
      depOp: [dep0Op, dep1Op, dep2Op],
      badges: [
        {
          shown: badge0Shown,
          val: OUTPUT_VALUES[0],
          stroke: 'var(--sk-accent)',
          strokeW: 3.5 + mergePulse * 2.0,
          alpha: badgeAlpha
        },
        {
          shown: badge1Shown,
          val: OUTPUT_VALUES[1],
          stroke: 'var(--sk-navy)',
          strokeW: 3,
          alpha: badgeAlpha
        },
        {
          shown: badge2Shown,
          val: OUTPUT_VALUES[2],
          stroke: 'var(--sk-accent)',
          strokeW: 3.5 + mergePulse * 2.0,
          alpha: badgeAlpha
        }
      ],
      extrasActive: true,
      extraStates: extraStates,
      fansOp: [fanW1, fanW1, fanW2, fanW2],
      rippleLowerP: rippleLowerP,
      rippleUpperP: rippleUpperP
    };
  }

  Scene.register(SLIDE_ID, {
    setup: function (api) {
      var slide = api.slide;
      attrCache = new WeakMap();
      currentStep = 1;

      var beltTreads = q(slide, 'belt-treads');
      var yTicks = q(slide, 'y-ticks');
      var outputTicks = q(slide, 'output-ticks');
      var extraStemsGroup = q(slide, 'extra-stems');
      var ghostTracesGroup = q(slide, 'ghost-traces');
      var outputLabelsGroup = q(slide, 'output-labels');

      buildBeltTreads(beltTreads);
      buildYTicks(yTicks);
      buildSlotTicks(outputTicks);

      // Departure ghosts, fanned convergence ghosts, and ripple rings live outside jaws
      var depGhosts = buildDepartureGhosts(extraStemsGroup);
      var convergence = buildFannedGhostsAndRipples(extraStemsGroup);

      // Traveling stem and ghost geometry is behind the rail plates.
      var extraStems = buildTravelingExtraStems(ghostTracesGroup);
      var badges = buildOutputBadges(outputLabelsGroup);

      var stems = [];
      for (var i = 0; i < 3; i++) {
        stems.push({
          g: q(slide, 'stem-' + i),
          ghostLine: q(slide, 'stem-' + i + '-ghost-line'),
          ghostTip: q(slide, 'stem-' + i + '-ghost-tip'),
          shaft: q(slide, 'stem-' + i + '-shaft'),
          tip: q(slide, 'stem-' + i + '-tip'),
          core: q(slide, 'stem-' + i + '-tip-core'),
          label: q(slide, 'stem-' + i + '-label')
        });
      }

      els = {
        beltTreads: beltTreads,
        leftPulleyRotor: q(slide, 'left-pulley-rotor'),
        rightPulleyRotor: q(slide, 'right-pulley-rotor'),
        upperJaw: q(slide, 'upper-jaw'),
        lowerJaw: q(slide, 'lower-jaw'),
        upperClampActive: q(slide, 'upper-clamp-active'),
        lowerClampActive: q(slide, 'lower-clamp-active'),
        stems: stems,
        depGhosts: depGhosts,
        fans: convergence.fans,
        ripples: convergence.ripples,
        extraStems: extraStems,
        badges: badges
      };
    },

    step: function (n) {
      if (n >= 3) currentStep = 3;
      else if (n === 2) currentStep = 2;
      else currentStep = 1;
    },

    draw: function (api, t) {
      if (!els) return;
      var stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      var tau = Math.max(0, t - stepStarted);

      var frame;
      if (currentStep === 1) frame = evalStep1(tau, t);
      else if (currentStep === 2) frame = evalStep2(tau, t);
      else frame = evalStep3(tau, t);

      // Conveyor treads and pulleys stay in exact physical lockstep with belt travel
      var beltPos = frame.beltPos;
      var treadOffset = ((beltPos % TREAD_STEP) + TREAD_STEP) % TREAD_STEP;
      setAttr(els.beltTreads, 'transform', 'translate(' + fnum(treadOffset) + ' 0)');
      setAttr(els.leftPulleyRotor, 'transform', 'rotate(' + fnum((beltPos / LEFT_PULLEY_R) * RAD_TO_DEG) + ')');
      setAttr(els.rightPulleyRotor, 'transform', 'rotate(' + fnum((beltPos / RIGHT_PULLEY_R) * RAD_TO_DEG) + ')');

      // Press jaws & active clamping shoes
      setAttr(els.upperJaw, 'transform', 'translate(0 ' + fnum(frame.upperKick) + ')');
      setAttr(els.lowerJaw, 'transform', 'translate(0 ' + fnum(frame.lowerKick) + ')');
      setAttr(els.upperClampActive, 'opacity', fnum(frame.upperShoeOp));
      setAttr(els.lowerClampActive, 'opacity', fnum(frame.lowerShoeOp));

      // Primary riding stems
      for (var i = 0; i < 3; i++) {
        computeStemRender(els.stems[i], frame.stems[i], frame.dashFlow);
        setAttr(els.depGhosts[i], 'opacity', fnum(frame.depOp[i]));
        var b = frame.badges[i];
        updateBadge(els.badges[i], b.shown, b.val, b.stroke, b.strokeW, b.alpha);
      }

      // Step 3 traveling extra stems
      for (var j = 0; j < els.extraStems.length; j++) {
        var es = els.extraStems[j];
        if (frame.extrasActive && frame.extraStates[j].opacity > 0.01) {
          var st = frame.extraStates[j];
          computeStemRender(es, {
            val: es.spec.val,
            x: st.x,
            clampP: st.clampP,
            opacity: st.opacity,
            accent: st.accent,
            shaftAccent: st.accent && st.clampP > 0 && st.clampP < 1,
            ghostOpacity: st.ghostOpacity,
            ghostCalm: false,
            labelOpacity: st.labelOpacity
          }, frame.dashFlow);
        } else {
          setAttr(es.g, 'opacity', 0);
        }
      }

      // Step 3 fanned convergence connectors & rings
      var fanDash = -((t * 32) % 11);
      for (var k = 0; k < els.fans.length; k++) {
        var fan = els.fans[k];
        var fOp = frame.fansOp[k];
        setAttr(fan.g, 'opacity', fnum(fOp));
        if (fOp > 0.01) {
          setAttr(fan.line, 'stroke-dashoffset', fnum(fanDash));
        }
      }

      // Step 3 convergence ripple rings
      var rippleStroke = currentStep === 3 && tau % CYCLE_3 >= 6.43 ? 2.5 : 3.5;
      var rippleBaseOp = currentStep === 3 && tau % CYCLE_3 >= 6.43 ? 0.52 : 0.88;
      updateRipple(els.ripples.lower, frame.rippleLowerP, 34, rippleStroke, rippleBaseOp);
      updateRipple(els.ripples.upper, frame.rippleUpperP, 34, rippleStroke, rippleBaseOp);
    },

    dispose: function () {
      els = null;
      attrCache = null;
    }
  });
})();

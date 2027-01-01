(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const SLIDE_ID = 'order-limits';

  // Exact geometry derived from scene.svg
  const CYCLE = 9.6;
  const HOLD_START = 5.76;
  const RESET_START = 8.8;
  const BEAT_DUR = 0.72; // 8 * 0.72 = 5.76 s
  const RESET_DUR = CYCLE - RESET_START; // 0.80 s

  // Main stem conveyor (left side, clipped x: 0..858, y: 434..552)
  const STEM_Y0 = 493;
  const STEM_SCALE = 18;
  const STEM_STEP = 64;
  const STEM_COUNT = 16; // multiple of Signals.D length (8) for seamless wrap
  const STEM_WRAP = STEM_COUNT * STEM_STEP; // 1024 px
  const STEM_OFFSET_X = -92; // slot 14 sits at x = 804 just left of switch housing (814)

  // Amplitude bins (top branch)
  const BIN_COUNT = 5; // values -2, -1, 0, 1, 2
  const BIN_X0 = 1372;
  const BIN_STEP = 96;
  const GATE_X0 = 1350;
  const GATE_Y = 286;
  const GATE_OPEN_DEG = 46;
  const BIN_RAIL_START_X = 1030;
  const BIN_RAIL_Y = 276;
  const BIN_FLOOR_TOKEN_Y = 367; // inner floor 378, token half-height 10 + 1 px clearance
  const BIN_STACK_STEP = 22;

  // Rank patterns stencil (middle branch)
  const RANK_Y0 = 560;
  const RANK_SCALE = 18;
  const RANK_X0 = 1332;
  const RANK_STEP = 64;
  const RANK_PIN_X = [1332, 1396, 1460];
  const RANK_LIFT_Y = 504;
  const RANK_STREAM_COUNT = 8;
  const RANK_STREAM_WRAP = RANK_STREAM_COUNT * RANK_STEP; // 512 px
  const RANK_STREAM_BASE_X = 980;
  const RANK_STREAM_FADE_START = 1236;
  const RANK_STREAM_FADE_END = 1294;

  // Repeat spacing track (bottom branch)
  const REPEAT_Y0 = 758;
  const REPEAT_SCALE = 18;
  const REPEAT_X0 = 1090;
  const REPEAT_STEP = 62;
  const REPEAT_ORIG_COUNT = 12; // 8-sample record + 4-sample periodic continuation to x=1772
  const REPEAT_BRACKET_DEFAULT_SHIFT = 248; // 4 * 62

  // Branch cubic Bezier curves matching #order-limits-rails
  const CURVE_DEFS = [
    [[860, 493], [938, 493], [942, 278], [1030, 278]], // upper -> bins
    [[860, 493], [925, 493], [955, 560], [1030, 560]], // middle -> rank
    [[860, 493], [940, 493], [938, 758], [1030, 758]], // lower -> repeat
  ];

  // Stencil step schedule: [start, end, fromK, toK]
  const STENCIL_STEPS = [
    [0.65, 1.1, 0, 1],
    [1.7, 2.15, 1, 2],
    [2.75, 3.2, 2, 3],
    [3.8, 4.25, 3, 4],
    [4.85, 5.3, 4, 5],
    [RESET_START, CYCLE, 5, 0],
  ];

  // Carriage lag schedule: [start, end, fromLag, toLag]
  // Built dynamically from discovered repeat period in setup; fallback shape 0..period
  let carriageSteps = [];

  // Runtime state and cached DOM references
  let ready = false;
  let D = [];
  let binPlan = []; // { val, binIdx, binX, stackY } for k = 0..D.length-1
  let repeatPeriod = 4;
  let repeatAnchorIdx = 6;
  let repeatAnchorX = 1462;
  let matchCache = {}; // lag -> array of booleans for copy indices 0..D.length-1
  let curves = [];

  let els = null;
  let stemNodes = [];
  let pulseNodes = []; // [branch][slot] => { g, halo }
  let binTokenNodes = [];
  let rankStreamNodes = [];
  let rankStemNodes = []; // { line, dot }
  let repeatMatchNodes = []; // { g, baseOp }

  let currentStep = 1;
  let prevStep = 1;
  let lastRankK = -1;
  let lastRankLitK = -1;
  let lastGateDeg = [];
  let lastStemBeat = -1;
  let lastStepBlend = -1;
  let lastMatchLag = -1;

  function el(tag, attrs, parent) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function clearGroup(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function clamp01(v) {
    return v < 0 ? 0 : (v > 1 ? 1 : v);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function smoothstep(u) {
    const c = clamp01(u);
    return c * c * (3 - 2 * c);
  }

  function easeInQuad(u) {
    const c = clamp01(u);
    return c * c;
  }

  function easeOutQuad(u) {
    const c = clamp01(u);
    return 1 - (1 - c) * (1 - c);
  }

  function easeOutCubic(u) {
    const c = clamp01(u);
    const inv = 1 - c;
    return 1 - inv * inv * inv;
  }

  function easeInOutCubic(u) {
    const c = clamp01(u);
    return c < 0.5 ? 4 * c * c * c : 1 - Math.pow(-2 * c + 2, 3) / 2;
  }

  function evalCubic(def, u) {
    const inv = 1 - u;
    const b0 = inv * inv * inv;
    const b1 = 3 * inv * inv * u;
    const b2 = 3 * inv * u * u;
    const b3 = u * u * u;
    return [
      b0 * def[0][0] + b1 * def[1][0] + b2 * def[2][0] + b3 * def[3][0],
      b0 * def[0][1] + b1 * def[1][1] + b2 * def[2][1] + b3 * def[3][1],
    ];
  }

  function makeCurveSampler(def, samples) {
    const pts = [];
    const lens = [0];
    let total = 0;
    let prev = evalCubic(def, 0);
    pts.push(prev);
    for (let i = 1; i <= samples; i++) {
      const p = evalCubic(def, i / samples);
      total += Math.hypot(p[0] - prev[0], p[1] - prev[1]);
      pts.push(p);
      lens.push(total);
      prev = p;
    }
    return { pts: pts, lens: lens, total: total };
  }

  function sampleCurve(curve, u) {
    const target = clamp01(u) * curve.total;
    const lens = curve.lens;
    const pts = curve.pts;
    let lo = 0;
    let hi = lens.length - 1;
    while (lo + 1 < hi) {
      const mid = (lo + hi) >> 1;
      if (lens[mid] < target) lo = mid;
      else hi = mid;
    }
    const segLen = lens[hi] - lens[lo];
    const frac = segLen > 0 ? (target - lens[lo]) / segLen : 0;
    return [
      pts[lo][0] + (pts[hi][0] - pts[lo][0]) * frac,
      pts[lo][1] + (pts[hi][1] - pts[lo][1]) * frac,
    ];
  }

  function findPeriod(arr) {
    const n = arr.length;
    for (let lag = 1; lag <= Math.floor(n / 2); lag++) {
      let ok = true;
      for (let i = 0; i + lag < n; i++) {
        if (arr[i] !== arr[i + lag]) {
          ok = false;
          break;
        }
      }
      if (ok) return lag;
    }
    return n;
  }

  function computeMatches(arr, lag) {
    const out = [];
    for (let i = 0; i < arr.length; i++) {
      const origIdx = i + lag;
      out.push(origIdx < REPEAT_ORIG_COUNT && arr[i] === arr[origIdx % arr.length]);
    }
    return out;
  }

  function buildCarriageSchedule(period) {
    const steps = [];
    const moveStart0 = 0.8;
    const gap = 1.2;
    for (let lag = 0; lag < period; lag++) {
      const s = moveStart0 + lag * gap;
      const dur = lag === period - 1 ? 0.65 : 0.55;
      steps.push([s, s + dur, lag, lag + 1]);
    }
    steps.push([RESET_START, CYCLE, period, 0]);
    return steps;
  }

  function getSwitchAngle(p) {
    if (p < HOLD_START) {
      const beatIdx = Math.min(D.length - 1, Math.floor(p / BEAT_DUR));
      const u = (p - beatIdx * BEAT_DUR) / BEAT_DUR;
      if (u < 0.22) return -22;
      if (u < 0.34) return lerp(-22, 0, easeInOutCubic((u - 0.22) / 0.12));
      if (u < 0.46) return 0;
      if (u < 0.58) return lerp(0, 22, easeInOutCubic((u - 0.46) / 0.12));
      if (u < 0.72) return 22;
      return lerp(22, -22, easeInOutCubic((u - 0.72) / 0.28));
    }
    const ip = (p - HOLD_START) / (CYCLE - HOLD_START);
    return -22 * Math.cos(ip * Math.PI * 2);
  }

  function getStepBlend(api, t) {
    const start = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const age = Math.max(0, t - start);
    const ramp = easeInOutCubic(clamp01(age / 0.45));
    if (currentStep >= 2) return prevStep >= 2 ? 1 : ramp;
    return prevStep >= 2 ? 1 - ramp : 0;
  }

  function updateRankPolyAndDots(k) {
    const pts = [];
    for (let i = 0; i < 3; i++) {
      const val = D[(k + i) % D.length];
      const cy = RANK_Y0 - val * RANK_SCALE;
      pts.push(RANK_PIN_X[i] + ',' + cy.toFixed(1));
      els.rankDots[i].setAttribute('cy', cy.toFixed(1));
    }
    els.rankPoly.setAttribute('points', pts.join(' '));
  }

  function updateRankStemHighlight(activeK) {
    for (let i = 0; i < rankStemNodes.length; i++) {
      const active = i >= activeK && i <= activeK + 2;
      const item = rankStemNodes[i];
      if (active) {
        item.line.setAttribute('stroke', 'var(--sk-navy)');
        item.line.setAttribute('stroke-width', '3.8');
        item.dot.setAttribute('fill', 'var(--sk-blue-mid)');
        item.dot.setAttribute('stroke', 'var(--sk-navy)');
      } else {
        item.line.setAttribute('stroke', 'var(--sk-blue-line)');
        item.line.setAttribute('stroke-width', '3');
        item.dot.setAttribute('fill', 'var(--sk-pale-strong)');
        item.dot.setAttribute('stroke', 'var(--sk-blue-line)');
      }
    }
  }

  function getStencilState(p) {
    for (let i = 0; i < STENCIL_STEPS.length; i++) {
      const st = STENCIL_STEPS[i];
      if (p >= st[0] && p < st[1]) {
        const u = (p - st[0]) / (st[1] - st[0]);
        const slideU = clamp01((u - 0.18) / 0.56);
        const slideK = lerp(st[2], st[3], easeInOutCubic(slideU));
        let lift;
        if (u < 0.24) {
          lift = easeOutQuad(u / 0.24);
        } else if (u < 0.72) {
          lift = 1;
        } else {
          const d = (u - 0.72) / 0.28;
          lift = d < 0.7
            ? 1 - easeInQuad(d / 0.7)
            : Math.sin(((d - 0.7) / 0.3) * Math.PI) * 0.1;
        }
        let polyOp;
        if (u < 0.22) polyOp = 1 - u / 0.22;
        else if (u < 0.76) polyOp = 0;
        else polyOp = (u - 0.76) / 0.24;

        const displayK = u < 0.5 ? st[2] : st[3];
        return {
          tx: slideK * RANK_STEP,
          lift: lift,
          polyOp: polyOp,
          displayK: displayK,
          litK: u < 0.5 ? st[2] : st[3],
        };
      }
    }
    if (p < STENCIL_STEPS[0][0]) {
      return { tx: 0, lift: 0, polyOp: 1, displayK: 0, litK: 0 };
    }
    return { tx: 5 * RANK_STEP, lift: 0, polyOp: 1, displayK: 5, litK: 5 };
  }

  function getCarriageState(p) {
    for (let i = 0; i < carriageSteps.length; i++) {
      const st = carriageSteps[i];
      if (p >= st[0] && p < st[1]) {
        const u = (p - st[0]) / (st[1] - st[0]);
        const lagFloat = lerp(st[2], st[3], easeInOutCubic(u));
        // Match rings fade cleanly only when leaving repeatPeriod
        const leaving = st[2] === repeatPeriod && st[3] === 0;
        return {
          tx: lagFloat * REPEAT_STEP,
          settledLag: -1,
          matchFade: leaving ? clamp01(1 - (p - st[0]) / 0.2) : 0,
        };
      }
    }
    if (p < carriageSteps[0][0]) {
      return { tx: 0, settledLag: 0, matchFade: 0 };
    }
    const lastActive = carriageSteps[carriageSteps.length - 2];
    if (p >= lastActive[1] && p < RESET_START) {
      return {
        tx: repeatPeriod * REPEAT_STEP,
        settledLag: repeatPeriod,
        matchFade: clamp01((p - lastActive[1] + 0.03) / 0.24),
      };
    }
    // Dwell between intermediate lags
    for (let i = 0; i < carriageSteps.length - 2; i++) {
      const st = carriageSteps[i];
      const next = carriageSteps[i + 1];
      if (p >= st[1] && p < next[0]) {
        const lag = st[3];
        return { tx: lag * REPEAT_STEP, settledLag: lag, matchFade: 1 };
      }
    }
    return { tx: 0, settledLag: 0, matchFade: 0 };
  }

  function buildStemSamples() {
    clearGroup(els.stemSamples);
    stemNodes = [];
    const n = D.length;
    for (let j = 0; j < STEM_COUNT; j++) {
      const sampleIdx = ((14 - j) % n + n) % n;
      const val = D[sampleIdx];
      const cy = STEM_Y0 - val * STEM_SCALE;
      const g = el('g', { transform: 'translate(0 0)' }, els.stemSamples);
      el('line', {
        x1: '0',
        y1: STEM_Y0,
        x2: '0',
        y2: cy,
        stroke: 'var(--sk-navy)',
        'stroke-width': '3.5',
        'stroke-linecap': 'round',
      }, g);
      el('circle', {
        cx: '0',
        cy: cy,
        r: '8',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.5',
      }, g);
      stemNodes.push(g);
    }
  }

  function buildBranchPulses() {
    clearGroup(els.branchPulses);
    pulseNodes = [];
    for (let b = 0; b < 3; b++) {
      const list = [];
      for (let s = 0; s < 2; s++) {
        const g = el('g', { transform: 'translate(860 493)', opacity: '0' }, els.branchPulses);
        const halo = el('circle', {
          cx: '0',
          cy: '0',
          r: '10',
          fill: 'none',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2',
          opacity: '0',
        }, g);
        el('circle', {
          cx: '0',
          cy: '0',
          r: '6',
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.2',
        }, g);
        list.push({ g: g, halo: halo });
      }
      pulseNodes.push(list);
    }
  }

  function buildBinTokens() {
    clearGroup(els.binTokens);
    binTokenNodes = [];
    const counts = [];
    for (let i = 0; i < BIN_COUNT; i++) counts.push(0);
    binPlan = [];

    for (let k = 0; k < D.length; k++) {
      const val = D[k];
      const binIdx = Math.max(0, Math.min(BIN_COUNT - 1, Math.round(val + 2)));
      const slot = counts[binIdx];
      counts[binIdx] += 1;
      const binX = BIN_X0 + binIdx * BIN_STEP;
      const stackY = BIN_FLOOR_TOKEN_Y - slot * BIN_STACK_STEP;
      binPlan.push({ val: val, binIdx: binIdx, binX: binX, stackY: stackY });

      const g = el('g', {
        transform: 'translate(' + binX + ' ' + stackY + ')',
        opacity: '0',
      }, els.binTokens);
      el('rect', {
        x: '-24',
        y: '-10',
        width: '48',
        height: '20',
        rx: '10',
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2.6',
      }, g);
      el('circle', {
        cx: '0',
        cy: '0',
        r: '3.5',
        fill: 'var(--sk-blue-mid)',
      }, g);
      binTokenNodes.push(g);
    }
  }

  function buildRankStream() {
    clearGroup(els.rankStream);
    rankStreamNodes = [];
    const n = D.length;
    for (let j = 0; j < RANK_STREAM_COUNT; j++) {
      const val = D[((n - j) % n + n) % n];
      const cy = RANK_Y0 - val * RANK_SCALE;
      const g = el('g', { transform: 'translate(980 0)', opacity: '0' }, els.rankStream);
      el('line', {
        x1: '0',
        y1: RANK_Y0,
        x2: '0',
        y2: cy,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '3',
        'stroke-linecap': 'round',
      }, g);
      el('circle', {
        cx: '0',
        cy: cy,
        r: '6',
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2.2',
      }, g);
      rankStreamNodes.push(g);
    }
  }

  function buildRankStems() {
    clearGroup(els.rankStems);
    rankStemNodes = [];
    for (let i = 0; i < D.length; i++) {
      const x = RANK_X0 + i * RANK_STEP;
      const cy = RANK_Y0 - D[i] * RANK_SCALE;
      const line = el('line', {
        x1: x,
        y1: RANK_Y0,
        x2: x,
        y2: cy,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '3',
        'stroke-linecap': 'round',
      }, els.rankStems);
      const dot = el('circle', {
        cx: x,
        cy: cy,
        r: '7.5',
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2.5',
      }, els.rankStems);
      rankStemNodes.push({ line: line, dot: dot });
    }
  }

  function buildRepeatOrig() {
    clearGroup(els.repeatOrig);
    const n = D.length;
    for (let i = 0; i < REPEAT_ORIG_COUNT; i++) {
      const x = REPEAT_X0 + i * REPEAT_STEP;
      const val = D[i % n];
      const cy = REPEAT_Y0 - val * REPEAT_SCALE;
      const isCont = i >= n;
      el('line', {
        x1: x,
        y1: REPEAT_Y0,
        x2: x,
        y2: cy,
        stroke: isCont ? 'var(--sk-blue-line)' : 'var(--sk-navy)',
        'stroke-width': isCont ? '3' : '3.5',
        'stroke-linecap': 'round',
        'stroke-dasharray': isCont ? '6 4' : 'none',
      }, els.repeatOrig);
      el('circle', {
        cx: x,
        cy: cy,
        r: isCont ? '7' : '7.5',
        fill: isCont ? 'var(--sk-pale-strong)' : 'var(--sk-blue-mid)',
        stroke: isCont ? 'var(--sk-blue-line)' : 'var(--sk-navy)',
        'stroke-width': '2.5',
      }, els.repeatOrig);
    }
  }

  function buildRepeatCopyStems() {
    clearGroup(els.repeatCopyStems);
    for (let i = 0; i < D.length; i++) {
      const x = REPEAT_X0 + i * REPEAT_STEP;
      const cy = REPEAT_Y0 - D[i] * REPEAT_SCALE;
      el('line', {
        x1: x,
        y1: REPEAT_Y0,
        x2: x,
        y2: cy,
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': '2.8',
        'stroke-linecap': 'round',
      }, els.repeatCopyStems);
      el('circle', {
        cx: x,
        cy: cy,
        r: '5.5',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': '2.6',
      }, els.repeatCopyStems);
    }
  }

  function buildRepeatMatches() {
    clearGroup(els.repeatMatches);
    repeatMatchNodes = [];
    for (let i = 0; i < D.length; i++) {
      const x = REPEAT_X0 + (i + repeatPeriod) * REPEAT_STEP;
      const cy = REPEAT_Y0 - D[i] * REPEAT_SCALE;
      const g = el('g', {
        transform: 'translate(' + x + ' ' + cy + ') scale(1)',
        opacity: '0',
      }, els.repeatMatches);
      el('circle', {
        cx: '0',
        cy: '0',
        r: '10.5',
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': '3.2',
      }, g);
      el('circle', {
        cx: '0',
        cy: '0',
        r: '3',
        fill: 'var(--sk-accent)',
      }, g);
      repeatMatchNodes.push({
        g: g,
        x: x,
        cy: cy,
        baseOp: i + repeatPeriod < D.length ? 1 : 0.78,
      });
    }
  }

  Scene.register(SLIDE_ID, {
    setup(api) {
      ready = false;
      if (typeof Signals === 'undefined' || !Signals.D || !Signals.D.length) return;
      const root = api && api.slide ? api.slide : null;
      if (!root) return;

      D = Signals.D.slice();
      repeatPeriod = findPeriod(D);
      repeatAnchorIdx = repeatPeriod;
      for (let i = repeatPeriod; i < D.length; i++) {
        if (D[i] > D[repeatAnchorIdx]) repeatAnchorIdx = i;
      }
      repeatAnchorX = REPEAT_X0 + repeatAnchorIdx * REPEAT_STEP;

      matchCache = {};
      for (let lag = 1; lag <= repeatPeriod; lag++) {
        matchCache[lag] = computeMatches(D, lag);
      }
      carriageSteps = buildCarriageSchedule(repeatPeriod);

      curves = [];
      for (let i = 0; i < CURVE_DEFS.length; i++) {
        curves.push(makeCurveSampler(CURVE_DEFS[i], 48));
      }

      const q = function (suffix) {
        return root.querySelector('#' + SLIDE_ID + '-' + suffix);
      };

      els = {
        switchBlade: q('switch-blade'),
        stemSamples: q('stem-samples'),
        branchPulses: q('branch-pulses'),
        gates: [q('gate-0'), q('gate-1'), q('gate-2'), q('gate-3'), q('gate-4')],
        binTokens: q('bin-tokens'),
        binActive: q('bin-active'),
        rankStream: q('rank-stream'),
        rankStems: q('rank-stems'),
        stencil: q('stencil'),
        pinRods: [q('pin-rod-0'), q('pin-rod-1'), q('pin-rod-2')],
        pinFeet: [q('pin-foot-0'), q('pin-foot-1'), q('pin-foot-2')],
        rankPoly: q('rank-poly'),
        rankDots: [q('rank-dot-0'), q('rank-dot-1'), q('rank-dot-2')],
        repeatOrig: q('repeat-orig'),
        repeatCopy: q('repeat-copy'),
        repeatCopyStems: q('repeat-copy-stems'),
        repeatMatches: q('repeat-matches'),
        bracketBar: q('repeat-bracket-bar'),
        bracketLeft: q('repeat-bracket-left'),
        bracketRight: q('repeat-bracket-right'),
        bracketArrowL: q('repeat-bracket-arrow-l'),
        bracketArrowR: q('repeat-bracket-arrow-r'),
      };

      if (!els.stemSamples || !els.binTokens || !els.rankStems || !els.repeatOrig || !els.repeatCopyStems) {
        return;
      }

      buildStemSamples();
      buildBranchPulses();
      buildBinTokens();
      buildRankStream();
      buildRankStems();
      buildRepeatOrig();
      buildRepeatCopyStems();
      buildRepeatMatches();

      currentStep = 1;
      prevStep = 1;
      lastRankK = -1;
      lastRankLitK = -1;
      lastGateDeg = [NaN, NaN, NaN, NaN, NaN];
      lastStemBeat = -1;
      lastStepBlend = -1;
      lastMatchLag = -1;
      ready = true;
    },

    step(n, api) {
      const next = typeof n === 'number' && n >= 1 ? n : 1;
      if (next !== currentStep) {
        prevStep = currentStep;
        currentStep = next;
      }
      if (ready && api && typeof api.t === 'number') {
        this.draw(api, api.t, 0);
      }
    },

    draw(api, t) {
      if (!ready) return;
      const time = typeof t === 'number' ? t : 0;
      const p = ((time % CYCLE) + CYCLE) % CYCLE;
      const stepBlend = getStepBlend(api, time);
      const pulseScale = 1 + 0.35 * stepBlend;

      // 1. Switch blade
      const bladeDeg = getSwitchAngle(p);
      els.switchBlade.setAttribute('transform', 'rotate(' + bladeDeg.toFixed(2) + ' 852 493)');

      // 2. Main stem conveyor (one beat per sample, seamless wrap over 1024 px = 16 * 64)
      let beatPos;
      if (p < HOLD_START) {
        const beatIdx = Math.min(D.length - 1, Math.floor(p / BEAT_DUR));
        const u = (p - beatIdx * BEAT_DUR) / BEAT_DUR;
        beatPos = beatIdx + easeInOutCubic(clamp01(u / 0.68));
      } else {
        beatPos = D.length;
      }
      const scrollPx = beatPos * STEM_STEP;
      for (let j = 0; j < stemNodes.length; j++) {
        const x = (((j * STEM_STEP + scrollPx) % STEM_WRAP) + STEM_WRAP) % STEM_WRAP + STEM_OFFSET_X;
        stemNodes[j].setAttribute('transform', 'translate(' + x.toFixed(2) + ' 0)');
      }
      lastStemBeat = beatPos;

      // 3. Branch pulses on the 3 curved rails
      const updateHalo = Math.abs(stepBlend - lastStepBlend) > 0.005;
      for (let b = 0; b < 3; b++) {
        const slots = pulseNodes[b];
        for (let s = 0; s < slots.length; s++) {
          const item = slots[s];
          let active = false;
          let u = 0;
          let op = 0;

          if (p < HOLD_START) {
            if (b > 0 && s === 0) {
              const beatIdx = Math.floor(p / BEAT_DUR);
              const bu = (p - beatIdx * BEAT_DUR) / BEAT_DUR;
              const startU = b === 1 ? 0.24 : 0.48;
              const durU = b === 1 ? 0.4 : 0.44;
              if (bu >= startU && bu <= startU + durU) {
                active = true;
                u = (bu - startU) / durU;
                op = (0.78 + 0.22 * stepBlend) * smoothstep(Math.min(u, 1 - u) * 8);
              }
            }
          } else {
            // Staggered calm relay pulses during hold & reset (3 full cycles in 3.84 s)
            const idleSpan = CYCLE - HOLD_START;
            const relayPeriod = idleSpan / 3; // 1.28 s
            const offset = b * 0.32;
            const ip = p - HOLD_START - offset;
            if (ip >= 0 && ip < idleSpan - 0.1) {
              const local = (ip % relayPeriod) / relayPeriod;
              if (s === 0 && local < 0.7) {
                active = true;
                u = easeInOutCubic(local / 0.7);
                op = (0.52 + 0.42 * stepBlend) * smoothstep(Math.min(u, 1 - u) * 6);
              }
            }
          }

          if (active) {
            const pt = sampleCurve(curves[b], u);
            item.g.setAttribute('transform', 'translate(' + pt[0].toFixed(1) + ' ' + pt[1].toFixed(1) + ') scale(' + pulseScale.toFixed(2) + ')');
            item.g.setAttribute('opacity', op.toFixed(2));
          } else {
            item.g.setAttribute('opacity', '0');
          }
          if (updateHalo) {
            item.halo.setAttribute('opacity', (stepBlend * 0.75).toFixed(2));
          }
        }
      }
      if (updateHalo) lastStepBlend = stepBlend;

      // 4. Amplitude bins: active flying token, gates, and settled hopper stacks
      const gateAngles = [0, 0, 0, 0, 0];
      const resetU = p >= RESET_START ? clamp01((p - RESET_START) / 0.52) : 0;
      const resetOp = p >= RESET_START ? 1 - easeOutQuad(resetU) : 1;
      const resetScale = p >= RESET_START ? lerp(1, 0.84, easeOutQuad(resetU)) : 1;

      const lastK = D.length - 1;
      if (p < HOLD_START) {
        const k = Math.min(lastK, Math.floor(p / BEAT_DUR));
        const u = (p - k * BEAT_DUR) / BEAT_DUR;
        const plan = binPlan[k];

        // Position active pill
        let ax;
        let ay;
        let aop = 1;
        if (u < 0.36) {
          const pt = sampleCurve(curves[0], u / 0.36);
          ax = pt[0];
          ay = pt[1] - 2;
          aop = smoothstep(u / 0.08);
        } else if (u < 0.66) {
          const ru = easeOutQuad((u - 0.36) / 0.3);
          ax = lerp(BIN_RAIL_START_X, plan.binX, ru);
          ay = BIN_RAIL_Y;
        } else if (u < 0.9) {
          const du = easeInQuad((u - 0.66) / 0.24);
          ax = plan.binX;
          ay = lerp(BIN_RAIL_Y, plan.stackY, du);
        } else {
          const su = (u - 0.9) / 0.1;
          ax = plan.binX;
          ay = plan.stackY - Math.sin(su * Math.PI) * 5;
        }
        els.binActive.setAttribute('transform', 'translate(' + ax.toFixed(1) + ' ' + ay.toFixed(1) + ')');
        els.binActive.setAttribute('opacity', aop.toFixed(2));

        // Open gate for active bin during drop
        if (u >= 0.48 && u < 0.99) {
          let gdeg;
          if (u < 0.62) gdeg = GATE_OPEN_DEG * easeOutQuad((u - 0.48) / 0.14);
          else if (u < 0.84) gdeg = GATE_OPEN_DEG;
          else {
            const cu = (u - 0.84) / 0.15;
            gdeg = GATE_OPEN_DEG * (1 - easeOutCubic(cu)) - Math.sin(cu * Math.PI) * 3.5 * cu;
          }
          gateAngles[plan.binIdx] = gdeg;
        }

        // Settled tokens 0..k-1
        for (let i = 0; i < binTokenNodes.length; i++) {
          if (i < k) {
            const tp = binPlan[i];
            binTokenNodes[i].setAttribute('transform', 'translate(' + tp.binX + ' ' + tp.stackY + ')');
            binTokenNodes[i].setAttribute('opacity', '1');
          } else {
            binTokenNodes[i].setAttribute('opacity', '0');
          }
        }
      } else {
        // Hold (5.76..8.80) and smooth fade reset (8.80..9.60)
        const finalPlan = binPlan[lastK];
        const breathY = p < RESET_START ? Math.sin(time * 2.4) * 0.6 : 0;
        els.binActive.setAttribute(
          'transform',
          'translate(' + finalPlan.binX + ' ' + (finalPlan.stackY + breathY).toFixed(2) + ') scale(' + resetScale.toFixed(3) + ')'
        );
        els.binActive.setAttribute('opacity', resetOp.toFixed(2));

        for (let i = 0; i < lastK; i++) {
          const tp = binPlan[i];
          const bY = p < RESET_START ? Math.sin(time * 2.2 + i * 0.6) * 0.5 : 0;
          binTokenNodes[i].setAttribute(
            'transform',
            'translate(' + tp.binX + ' ' + (tp.stackY + bY).toFixed(2) + ') scale(' + resetScale.toFixed(3) + ')'
          );
          binTokenNodes[i].setAttribute('opacity', resetOp.toFixed(2));
        }
        binTokenNodes[lastK].setAttribute('opacity', '0');
      }

      for (let b = 0; b < BIN_COUNT; b++) {
        const deg = gateAngles[b];
        if (Math.abs(deg - lastGateDeg[b]) > 0.05) {
          const hingeX = GATE_X0 + b * BIN_STEP;
          els.gates[b].setAttribute('transform', 'rotate(' + deg.toFixed(2) + ' ' + hingeX + ' ' + GATE_Y + ')');
          lastGateDeg[b] = deg;
        }
      }

      // 5. Rank patterns incoming feed stream (clipped x: 1028..1294)
      const feedScroll = time * 48;
      for (let j = 0; j < rankStreamNodes.length; j++) {
        const x = RANK_STREAM_BASE_X + (((j * RANK_STEP + feedScroll) % RANK_STREAM_WRAP) + RANK_STREAM_WRAP) % RANK_STREAM_WRAP;
        let fop = 0;
        if (x < RANK_STREAM_FADE_START) fop = 0.85;
        else if (x < RANK_STREAM_FADE_END) fop = 0.85 * (1 - smoothstep((x - RANK_STREAM_FADE_START) / (RANK_STREAM_FADE_END - RANK_STREAM_FADE_START)));
        rankStreamNodes[j].setAttribute('transform', 'translate(' + x.toFixed(1) + ' 0)');
        rankStreamNodes[j].setAttribute('opacity', fop.toFixed(2));
      }

      // 6. Rank patterns stencil carriage, pins, polyline, and active stems
      const st = getStencilState(p);
      els.stencil.setAttribute('transform', 'translate(' + st.tx.toFixed(2) + ' 0)');

      if (st.displayK !== lastRankK) {
        updateRankPolyAndDots(st.displayK);
        lastRankK = st.displayK;
      }
      if (st.litK !== lastRankLitK) {
        updateRankStemHighlight(st.litK);
        lastRankLitK = st.litK;
      }

      for (let i = 0; i < 3; i++) {
        const val = D[(st.displayK + i) % D.length];
        const targetFootY = (RANK_Y0 - val * RANK_SCALE) - 11;
        const footY = lerp(targetFootY, RANK_LIFT_Y, st.lift);
        els.pinRods[i].setAttribute('y2', footY.toFixed(1));
        els.pinFeet[i].setAttribute('transform', 'translate(' + RANK_PIN_X[i] + ' ' + footY.toFixed(1) + ')');
        els.rankDots[i].setAttribute('opacity', st.polyOp.toFixed(2));
      }
      els.rankPoly.setAttribute('opacity', st.polyOp.toFixed(2));
      const polyWidth = p >= 5.3 && p < RESET_START ? 4.2 + 0.8 * (0.5 + 0.5 * Math.sin(time * 3.0)) : 4.5;
      els.rankPoly.setAttribute('stroke-width', polyWidth.toFixed(2));

      // 7. Repeat spacing sliding copy, match rings, and dynamic bracket
      const cs = getCarriageState(p);
      els.repeatCopy.setAttribute('transform', 'translate(' + cs.tx.toFixed(2) + ' 0)');

      const lagMatches = cs.settledLag > 0 ? matchCache[cs.settledLag] : null;
      const showMatches = lagMatches && cs.matchFade > 0.01;
      for (let i = 0; i < repeatMatchNodes.length; i++) {
        const m = repeatMatchNodes[i];
        if (showMatches && lagMatches[i]) {
          const mx = REPEAT_X0 + i * REPEAT_STEP + cs.tx;
          const wave = 0.96 + 0.09 * (0.5 + 0.5 * Math.sin(time * 3.4 - i * 0.45));
          m.g.setAttribute('transform', 'translate(' + mx.toFixed(1) + ' ' + m.cy + ') scale(' + wave.toFixed(3) + ')');
          m.g.setAttribute('opacity', (m.baseOp * cs.matchFade).toFixed(2));
        } else if (lastMatchLag !== cs.settledLag || !showMatches) {
          m.g.setAttribute('opacity', '0');
        }
      }
      lastMatchLag = showMatches ? cs.settledLag : -1;

      // Dynamic bracket stretching from anchor peak on original to shifted copy
      const bShift = cs.tx - REPEAT_BRACKET_DEFAULT_SHIFT;
      const barOp = smoothstep((cs.tx - 4) / 14);
      const arrowOp = smoothstep((cs.tx - 24) / 22);
      els.bracketBar.setAttribute('x2', (repeatAnchorX + cs.tx).toFixed(2));
      els.bracketBar.setAttribute('opacity', barOp.toFixed(2));
      els.bracketLeft.setAttribute('opacity', barOp.toFixed(2));
      els.bracketRight.setAttribute('transform', 'translate(' + bShift.toFixed(2) + ' 0)');
      els.bracketRight.setAttribute('opacity', barOp.toFixed(2));
      els.bracketArrowL.setAttribute('opacity', arrowOp.toFixed(2));
      els.bracketArrowR.setAttribute('transform', 'translate(' + bShift.toFixed(2) + ' 0)');
      els.bracketArrowR.setAttribute('opacity', arrowOp.toFixed(2));
    },

    dispose() {
      ready = false;
      els = null;
      stemNodes = [];
      pulseNodes = [];
      binTokenNodes = [];
      rankStreamNodes = [];
      rankStemNodes = [];
      repeatMatchNodes = [];
      D = [];
      binPlan = [];
      matchCache = {};
      curves = [];
      carriageSteps = [];
    },
  });
})();

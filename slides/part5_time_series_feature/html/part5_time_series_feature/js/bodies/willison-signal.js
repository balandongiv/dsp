Scene.register('willison-signal', (() => {
  const NS = 'http://www.w3.org/2000/svg';
  const CYCLE = 10.0;
  const BEAT = 0.6;

  // Timeline windows inside each 10 s cycle
  const T_SCAN_END = 2.4;      // 4 beats of 0.6 s
  const T_HOLD1_END = 5.3;     // Hold 1 at threshold 2 (2.68 s after last ruler block lands at 2.62 s)
  const T_LIFT_END = 5.9;      // Rail lifts 2 -> 3
  const T_CHECK_END = 6.35;    // Verification sweep across lamps at threshold 3
  const T_HOLD2_END = 9.05;    // Hold 2 at threshold 3 (3.15 s after lift)
  const T_RETURN_END = 9.85;   // Smooth return to start state

  const TH_LOW = 2;
  const TH_HIGH = 3;

  // Geometry constants matching ART SVG coordinates exactly
  const S_X_START = 300;
  const S_X_SPAN = 480;
  const S_Y0 = 390;
  const S_PX = 26;

  const PISTON_Y0 = 652;
  const PISTON_PX = 50;
  const PISTON_W = 48;

  const RULER_X0 = 240;
  const RULER_W = 560;
  const RULER_YC = 750;
  const RULER_TRACK_H = 48;

  const CONDUIT_X0 = 802;
  const CONDUIT_X1 = 862;
  const CONDUIT_Y = 598;

  const BRACKET_X0 = 824;
  const BRACKET_X1 = 868;
  const BRACKET_Y = 750;

  // Runtime state
  let ready = false;
  let currentStep = 1;
  let stepStarted = 0;
  let lengthComplete = false;

  // Data derived strictly from Signals.S in setup
  let S = [];
  let N = 0;
  let diffs = [];
  let cum = [];
  let totalWL = 0;
  let rulerPx = 80;

  // Cached DOM references
  let refs = null;
  let attrCache = null;

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function setAttr(node, name, val) {
    if (!node) return;
    const str = String(val);
    let bag = attrCache.get(node);
    if (!bag) {
      bag = Object.create(null);
      attrCache.set(node, bag);
    }
    if (bag[name] !== str) {
      node.setAttribute(name, str);
      bag[name] = str;
    }
  }

  function setText(node, val) {
    if (!node) return;
    const str = String(val);
    if (node.textContent !== str) {
      node.textContent = str;
    }
  }

  function clamp(x, a, b) {
    return x < a ? a : (x > b ? b : x);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function easeInOut(u) {
    return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  }

  function easeOutCubic(u) {
    return 1 - Math.pow(1 - u, 3);
  }

  function easeOutBackSoft(u) {
    const c1 = 1.1;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(u - 1, 3) + c1 * Math.pow(u - 1, 2);
  }

  function xS(i) {
    return N > 1 ? S_X_START + i * (S_X_SPAN / (N - 1)) : S_X_START;
  }

  function yS(v) {
    return S_Y0 - v * S_PX;
  }

  function xDiff(k) {
    return (xS(k) + xS(k + 1)) * 0.5;
  }

  function yP(h) {
    return PISTON_Y0 - h * PISTON_PX;
  }

  function xR(u) {
    return RULER_X0 + u * rulerPx;
  }

  function fmt(n) {
    return Math.round(n * 100) / 100;
  }

  function clearGroup(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function getRailThreshold(phase) {
    if (phase < T_HOLD1_END) {
      return { th: TH_LOW, leverDeg: 22 };
    }
    if (phase < T_LIFT_END) {
      const u = clamp((phase - T_HOLD1_END) / (T_LIFT_END - T_HOLD1_END), 0, 1);
      const e = easeInOut(u);
      const elv = easeOutBackSoft(u);
      return {
        th: lerp(TH_LOW, TH_HIGH, e),
        leverDeg: lerp(22, -31, elv),
      };
    }
    if (phase < T_HOLD2_END) {
      return { th: TH_HIGH, leverDeg: -31 };
    }
    if (phase < 9.65) {
      const u = clamp((phase - T_HOLD2_END) / 0.6, 0, 1);
      const e = easeInOut(u);
      const elv = easeOutBackSoft(u);
      return {
        th: lerp(TH_HIGH, TH_LOW, e),
        leverDeg: lerp(-31, 22, elv),
      };
    }
    return { th: TH_LOW, leverDeg: 22 };
  }

  function getPlayheadX(phase) {
    if (phase < T_SCAN_END) {
      const k = Math.min(N - 2, Math.floor(phase / BEAT));
      const uBeat = (phase - k * BEAT) / BEAT;
      const moveU = clamp(uBeat / 0.42, 0, 1);
      return lerp(xS(k), xS(k + 1), easeInOut(moveU));
    }
    if (phase < T_HOLD2_END) {
      return xS(N - 1);
    }
    if (phase < T_RETURN_END) {
      const retU = clamp((phase - T_HOLD2_END) / (T_RETURN_END - T_HOLD2_END), 0, 1);
      return lerp(xS(N - 1), xS(0), easeInOut(retU));
    }
    return xS(0);
  }

  function getSpoolScroll(phase) {
    // Smooth periodic scroll in [0, 30] (multiple of 10 px groove spacing)
    if (phase < T_SCAN_END) {
      return 30 * (phase / T_SCAN_END);
    }
    if (phase < T_HOLD2_END) {
      return 30;
    }
    if (phase < T_RETURN_END) {
      const u = clamp((phase - T_HOLD2_END) / (T_RETURN_END - T_HOLD2_END), 0, 1);
      return 30 * (1 - easeInOut(u));
    }
    return 0;
  }

  // Returns absolute launch time [launchT, landT] for segment k's FIRST fill after entering step 2 or 3
  function getInitialLaunchWindow(k, sStart) {
    const pStart = ((sStart % CYCLE) + CYCLE) % CYCLE;
    if (sStart > 0.2 && pStart >= T_SCAN_END && pStart < T_HOLD2_END) {
      // Entered during a hold while pistons are standing: immediate clean cascade
      const t0 = sStart + k * 0.28;
      return { start: t0, end: t0 + 0.48 };
    }
    if (sStart > 0.2 && pStart >= 0.5 && pStart < T_SCAN_END) {
      // Entered mid-scan: already-passed beats cascade briskly, upcoming beats follow the playhead
      const cycleBase = Math.floor(sStart / CYCLE) * CYCLE;
      const beatLaunch = cycleBase + k * BEAT + 0.42;
      if (beatLaunch < sStart) {
        const t0 = sStart + k * 0.16;
        return { start: t0, end: t0 + 0.44 };
      }
      return { start: beatLaunch, end: beatLaunch + 0.40 };
    }
    const base = pStart >= T_HOLD2_END
      ? Math.ceil(sStart / CYCLE) * CYCLE
      : Math.floor(sStart / CYCLE) * CYCLE;
    const t0 = base + k * BEAT + 0.42;
    return { start: t0, end: t0 + 0.40 };
  }

  function applyTravellingBlock(tok, k, u, isProofWave, pistonHFrac) {
    if (u <= 0 || u >= 1) {
      setAttr(tok.g, 'opacity', '0');
      return;
    }
    const e = easeInOut(u);
    const sx = xDiff(k);
    const startLen = Math.max(24, diffs[k] * PISTON_PX * pistonHFrac);
    const sy = PISTON_Y0 - startLen * 0.5;
    const ex = xR(cum[k]) + diffs[k] * rulerPx * 0.5;
    const ey = RULER_YC;
    const endLen = diffs[k] * rulerPx;

    const tx = lerp(sx, ex, e);
    const ty = lerp(sy, ey, e);
    const rot = lerp(-90, 0, e);
    const len = lerp(startLen, endLen, e);

    let op = 1;
    if (u < 0.14) op = u / 0.14;
    else if (u > 0.86) op = (1 - u) / 0.14;
    if (isProofWave) op *= 0.88;

    setAttr(tok.g, 'opacity', fmt(op));
    setAttr(tok.g, 'transform', `translate(${fmt(tx)} ${fmt(ty)}) rotate(${fmt(rot)})`);
    setAttr(tok.rect, 'x', fmt(-len * 0.5));
    setAttr(tok.rect, 'width', fmt(len));
    setAttr(tok.rect, 'fill', isProofWave ? 'var(--sk-pale-strong)' : 'var(--sk-pale)');
    setAttr(tok.rect, 'stroke', isProofWave ? 'var(--sk-blue-line)' : 'var(--sk-blue-mid)');
    setAttr(tok.text, 'transform', `rotate(${fmt(-rot)})`);
    setAttr(tok.text, 'opacity', fmt(len >= 38 ? 1 : clamp((len - 24) / 14, 0, 1)));
  }

  function setup(api) {
    dispose();
    if (typeof Signals === 'undefined' || !Signals || !Array.isArray(Signals.S) || Signals.S.length < 2) {
      ready = false;
      return;
    }

    const slide = api && api.slide;
    if (!slide) {
      ready = false;
      return;
    }

    S = Signals.S.slice();
    N = S.length;
    diffs = [];
    cum = [0];
    for (let i = 0; i < N - 1; i++) {
      const d = Math.abs(S[i + 1] - S[i]);
      diffs.push(d);
      cum.push(cum[i] + d);
    }
    totalWL = cum[cum.length - 1];
    if (totalWL <= 0) {
      ready = false;
      return;
    }
    rulerPx = RULER_W / totalWL;
    attrCache = new WeakMap();

    const sAxisTicks = slide.querySelector('#willison-signal-s-axis-ticks');
    const sLinks = slide.querySelector('#willison-signal-s-links');
    const sStems = slide.querySelector('#willison-signal-s-stems');
    const sPlayhead = slide.querySelector('#willison-signal-s-playhead');
    const pistonTicks = slide.querySelector('#willison-signal-piston-ticks');
    const pistonsGroup = slide.querySelector('#willison-signal-pistons');
    const railGroup = slide.querySelector('#willison-signal-rail-group');
    const railLever = slide.querySelector('#willison-signal-rail-lever');
    const railContacts = slide.querySelector('#willison-signal-rail-contacts');
    const countValue = slide.querySelector('#willison-signal-count-value');
    const transferGroup = slide.querySelector('#willison-signal-transfer-group');
    const rulerSegments = slide.querySelector('#willison-signal-ruler-segments');
    const rulerTicks = slide.querySelector('#willison-signal-ruler-ticks');
    const wlValue = slide.querySelector('#willison-signal-wl-value');
    const feedSpool = slide.querySelector('#willison-signal-feed-spool');

    if (
      !sAxisTicks || !sLinks || !sStems || !sPlayhead ||
      !pistonTicks || !pistonsGroup || !railGroup || !railLever ||
      !railContacts || !countValue || !transferGroup ||
      !rulerSegments || !rulerTicks || !wlValue || !feedSpool
    ) {
      ready = false;
      return;
    }

    clearGroup(sAxisTicks);
    clearGroup(sLinks);
    clearGroup(sStems);
    clearGroup(pistonTicks);
    clearGroup(pistonsGroup);
    clearGroup(railContacts);
    clearGroup(transferGroup);
    clearGroup(rulerSegments);
    clearGroup(rulerTicks);

    // 1. S-chart y-axis ticks (0, 2, 4) and x-axis sample index ticks (1..N)
    const sYTicks = [0, 2, 4];
    for (let i = 0; i < sYTicks.length; i++) {
      const v = sYTicks[i];
      const ty = yS(v);
      el('line', {
        x1: 232, y1: ty, x2: 240, y2: ty,
        stroke: 'var(--sk-navy)', 'stroke-width': 3, 'stroke-linecap': 'round',
      }, sAxisTicks);
      const tNode = el('text', {
        x: 204, y: ty + 13, 'text-anchor': 'end',
        'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
        fill: 'var(--sk-navy)',
      }, sAxisTicks);
      tNode.textContent = String(v);
    }
    for (let i = 0; i < N; i++) {
      const tx = xS(i);
      el('line', {
        x1: tx, y1: S_Y0, x2: tx, y2: S_Y0 + 8,
        stroke: 'var(--sk-navy)', 'stroke-width': 3, 'stroke-linecap': 'round',
      }, sAxisTicks);
      const tNode = el('text', {
        x: tx, y: 440, 'text-anchor': 'middle',
        'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
        fill: 'var(--sk-navy)',
      }, sAxisTicks);
      tNode.textContent = String(i + 1);
    }

    // 2. S-chart stems, ghost polyline, active segments, dots, and halo rings
    const ghostPts = [];
    for (let i = 0; i < N; i++) {
      ghostPts.push(`${fmt(xS(i))},${fmt(yS(S[i]))}`);
    }
    el('polyline', {
      points: ghostPts.join(' '),
      fill: 'none', stroke: 'var(--sk-pale-border)',
      'stroke-width': 3, 'stroke-dasharray': '5 7',
      'stroke-linejoin': 'round', 'stroke-linecap': 'round',
    }, sStems);

    const sSamples = [];
    for (let i = 0; i < N; i++) {
      const sx = xS(i);
      const sy = yS(S[i]);
      const stem = el('line', {
        x1: sx, y1: S_Y0, x2: sx, y2: sy,
        stroke: 'var(--sk-pale-border)', 'stroke-width': 4, 'stroke-linecap': 'round',
      }, sStems);
      sSamples.push({ x: sx, y: sy, stem, dot: null, ring: null });
    }

    const sLines = [];
    for (let k = 0; k < N - 1; k++) {
      const ln = el('line', {
        x1: xS(k), y1: yS(S[k]), x2: xS(k), y2: yS(S[k]),
        stroke: 'var(--sk-blue-line)', 'stroke-width': 4.5,
        'stroke-linecap': 'round', opacity: 0,
      }, sStems);
      sLines.push(ln);
    }

    for (let i = 0; i < N; i++) {
      const sx = sSamples[i].x;
      const sy = sSamples[i].y;
      const ring = el('circle', {
        cx: sx, cy: sy, r: 8,
        fill: 'none', stroke: 'var(--sk-blue-mid)',
        'stroke-width': 2.5, opacity: 0,
      }, sStems);
      const dot = el('circle', {
        cx: sx, cy: sy, r: 7.5,
        fill: 'var(--sk-pale)', stroke: 'var(--sk-navy)',
        'stroke-width': 3,
      }, sStems);
      sSamples[i].ring = ring;
      sSamples[i].dot = dot;
    }

    // 3. Difference brackets & drop tokens linking S pairs down to pistons
    const links = [];
    for (let k = 0; k < N - 1; k++) {
      const x1 = xS(k);
      const x2 = xS(k + 1);
      const y1 = yS(S[k]);
      const y2 = yS(S[k + 1]);
      const yTop = Math.min(y1, y2);
      const yBot = Math.max(y1, y2);
      const xd = xDiff(k);

      const grp = el('g', { opacity: 0.25 }, sLinks);
      // Horizontal step shelves from each sample point to the midpoint gap column
      el('line', {
        x1: x1, y1: y1, x2: xd, y2: y1,
        stroke: 'var(--sk-blue-line)', 'stroke-width': 2.2,
        'stroke-dasharray': '4 5', 'stroke-linecap': 'round',
      }, grp);
      el('line', {
        x1: xd, y1: y2, x2: x2, y2: y2,
        stroke: 'var(--sk-blue-line)', 'stroke-width': 2.2,
        'stroke-dasharray': '4 5', 'stroke-linecap': 'round',
      }, grp);
      // Vertical difference bar on S chart
      const vBar = el('line', {
        x1: xd, y1: yTop, x2: xd, y2: yBot,
        stroke: 'var(--sk-blue-mid)', 'stroke-width': 5, 'stroke-linecap': 'round',
      }, grp);
      // Subtle vertical guide down to top of piston guideposts (cleanly between tick labels)
      const guide = el('line', {
        x1: xd, y1: Math.max(yBot, S_Y0), x2: xd, y2: 472,
        stroke: 'var(--sk-pale-border)', 'stroke-width': 2.2,
        'stroke-dasharray': '4 6', 'stroke-linecap': 'round',
      }, grp);
      // Drop packet moving from chart down toward piston k
      const packet = el('rect', {
        x: xd - 7, y: yTop, width: 14, height: Math.max(10, yBot - yTop),
        rx: 4, fill: 'var(--sk-blue-mid)', stroke: 'var(--sk-navy)',
        'stroke-width': 2, opacity: 0,
      }, sLinks);
      links.push({ grp, vBar, guide, packet, yTop, yBot, xd });
    }

    // 4. Piston y-axis ticks (0, 2, 3)
    const pYTicks = [0, 2, 3];
    for (let i = 0; i < pYTicks.length; i++) {
      const v = pYTicks[i];
      const ty = yP(v);
      const tNode = el('text', {
        x: 204, y: ty + 13, 'text-anchor': 'end',
        'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
        fill: 'var(--sk-navy)',
      }, pistonTicks);
      tNode.textContent = String(v);
    }

    // 5. Four data-driven pistons at xDiff(k) = 360, 480, 600, 720
    const pistons = [];
    for (let k = 0; k < N - 1; k++) {
      const xd = xDiff(k);
      const g = el('g', {}, pistonsGroup);
      const body = el('rect', {
        x: xd - PISTON_W * 0.5, y: PISTON_Y0, width: PISTON_W, height: 0,
        rx: 4, fill: 'var(--sk-pale)', stroke: 'var(--sk-navy)', 'stroke-width': 3.5,
      }, g);
      // One subtle second flat face tone along right inner side
      const tone = el('rect', {
        x: xd + PISTON_W * 0.5 - 12, y: PISTON_Y0, width: 10, height: 0,
        rx: 2, fill: 'var(--sk-pale-strong)', opacity: 0,
      }, g);
      // Flat piston crown band sitting flush at the top edge
      const cap = el('rect', {
        x: xd - PISTON_W * 0.5 + 2, y: PISTON_Y0, width: PISTON_W - 4, height: 8,
        rx: 2, fill: 'var(--sk-blue-mid)', opacity: 0,
      }, g);
      // Side seal grooves clear of center digit
      const sealL = el('line', {
        x1: xd - PISTON_W * 0.5 + 3, y1: PISTON_Y0, x2: xd - PISTON_W * 0.5 + 9, y2: PISTON_Y0,
        stroke: 'var(--sk-navy)', 'stroke-width': 2, opacity: 0,
      }, g);
      const sealR = el('line', {
        x1: xd + PISTON_W * 0.5 - 9, y1: PISTON_Y0, x2: xd + PISTON_W * 0.5 - 3, y2: PISTON_Y0,
        stroke: 'var(--sk-navy)', 'stroke-width': 2, opacity: 0,
      }, g);
      const label = el('text', {
        x: xd, y: 640, 'text-anchor': 'middle',
        'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
        fill: 'var(--sk-navy)', opacity: 0,
      }, g);
      label.textContent = String(diffs[k]);

      pistons.push({ g, body, tone, cap, sealL, sealR, label, xd, active: false });
    }

    // 6. Rail contact limit switches (ride inside #willison-signal-rail-group)
    const contacts = [];
    for (let k = 0; k < N - 1; k++) {
      const xd = xDiff(k);
      const g = el('g', {}, railContacts);
      // Micro-plunger under rail bottom edge (y=552)
      const plunger = el('rect', {
        x: xd - 6, y: 552, width: 12, height: 5,
        rx: 2, fill: 'var(--sk-blue-line)', stroke: 'var(--sk-navy)', 'stroke-width': 2,
      }, g);
      // Switch housing sitting on the face of the rail beam (y=534..552)
      const housing = el('rect', {
        x: xd - 14, y: 534, width: 28, height: 18,
        rx: 4, fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
      }, g);
      // Indicator lamp
      const lamp = el('circle', {
        cx: xd, cy: 543, r: 5,
        fill: 'var(--sk-pale-strong)', stroke: 'var(--sk-navy)', 'stroke-width': 2,
      }, g);
      // Expanding flat pulse ring on contact / verification
      const ring = el('circle', {
        cx: xd, cy: 543, r: 6,
        fill: 'none', stroke: 'var(--sk-accent)', 'stroke-width': 2.5, opacity: 0,
      }, g);
      contacts.push({ plunger, housing, lamp, ring, wasActive: false, hitTime: -99 });
    }

    // 7. Fixed ruler segments [2, 1, 3, 1] inside #willison-signal-ruler-segments
    const rulerSegs = [];
    for (let k = 0; k < N - 1; k++) {
      const sx = xR(cum[k]);
      const sw = diffs[k] * rulerPx;
      const g = el('g', { opacity: 0 }, rulerSegments);
      const fillTone = k % 2 === 0 ? 'var(--sk-pale-strong)' : 'var(--sk-pale)';
      const rect = el('rect', {
        x: sx + 1.5, y: RULER_YC - RULER_TRACK_H * 0.5 + 1.5,
        width: Math.max(4, sw - 3), height: RULER_TRACK_H - 3,
        rx: 4, fill: fillTone, stroke: 'var(--sk-blue-line)', 'stroke-width': 3,
      }, g);
      // Crisp flat top edge stripe (second subtle flat accent)
      el('rect', {
        x: sx + 6, y: RULER_YC - RULER_TRACK_H * 0.5 + 5,
        width: Math.max(2, sw - 12), height: 6,
        rx: 2, fill: 'var(--sk-card)',
      }, g);
      // Joint rivets safely away from center digit
      if (sw >= 70) {
        el('circle', { cx: sx + 10, cy: RULER_YC, r: 2.5, fill: 'var(--sk-pale-border)' }, g);
        el('circle', { cx: sx + sw - 10, cy: RULER_YC, r: 2.5, fill: 'var(--sk-pale-border)' }, g);
      }
      const txt = el('text', {
        x: sx + sw * 0.5, y: 764, 'text-anchor': 'middle',
        'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
        fill: 'var(--sk-navy)',
      }, g);
      txt.textContent = String(diffs[k]);
      rulerSegs.push({ g, rect, fillTone });
    }

    // 8. Fixed ruler scale ticks (minor at every integer, major labels at 0, 2, 4, totalWL)
    const majorSet = Object.create(null);
    majorSet[0] = true;
    majorSet[2] = true;
    majorSet[4] = true;
    majorSet[totalWL] = true;
    for (let u = 0; u <= totalWL; u++) {
      const tx = xR(u);
      const isMajor = Boolean(majorSet[u]);
      el('line', {
        x1: tx, y1: 774, x2: tx, y2: isMajor ? 786 : 780,
        stroke: isMajor ? 'var(--sk-navy)' : 'var(--sk-blue-line)',
        'stroke-width': isMajor ? 3 : 2, 'stroke-linecap': 'round',
      }, rulerTicks);
      if (isMajor) {
        const lbl = el('text', {
          x: tx, y: 834, 'text-anchor': 'middle',
          'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
          fill: 'var(--sk-navy)',
        }, rulerTicks);
        lbl.textContent = String(u);
      }
    }

    // 9. Transfer layer: 4 travelling blocks + conduit pulse + bracket pulse + anvil/window rings
    const travelling = [];
    for (let k = 0; k < N - 1; k++) {
      const g = el('g', { opacity: 0 }, transferGroup);
      const rect = el('rect', {
        x: -40, y: -22, width: 80, height: 44, rx: 5,
        fill: 'var(--sk-pale)', stroke: 'var(--sk-blue-mid)', 'stroke-width': 3.5,
      }, g);
      const text = el('text', {
        x: 0, y: 14, 'text-anchor': 'middle',
        'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
        fill: 'var(--sk-navy)',
      }, g);
      text.textContent = String(diffs[k]);
      travelling.push({ g, rect, text });
    }

    // Signal pulse riding conduit M802 598 L870 598 into counter
    const conduitPulse = el('circle', {
      cx: CONDUIT_X0, cy: CONDUIT_Y, r: 5.5,
      fill: 'var(--sk-accent)', stroke: 'var(--sk-navy)', 'stroke-width': 1.8, opacity: 0,
    }, transferGroup);

    // Proof pulse riding bracket x=824..868 y=750 into WL readout
    const bracketPulse = el('circle', {
      cx: BRACKET_X0, cy: BRACKET_Y, r: 5,
      fill: 'var(--sk-blue-mid)', stroke: 'var(--sk-navy)', 'stroke-width': 1.8, opacity: 0,
    }, transferGroup);

    // Crisp highlight outline around the 7-anvil stop when block 3 locks
    const anvilRing = el('rect', {
      x: 800, y: 714, width: 24, height: 72, rx: 5,
      fill: 'none', stroke: 'var(--sk-blue-mid)', 'stroke-width': 4, opacity: 0,
    }, transferGroup);

    // Subtle crisp border pulse on counter and WL windows
    const countWinRing = el('rect', {
      x: 884, y: 564, width: 122, height: 70, rx: 8,
      fill: 'none', stroke: 'var(--sk-accent)', 'stroke-width': 3.5, opacity: 0,
    }, transferGroup);

    const wlWinRing = el('rect', {
      x: 884, y: 716, width: 122, height: 70, rx: 8,
      fill: 'none', stroke: 'var(--sk-blue-mid)', 'stroke-width': 3.5, opacity: 0,
    }, transferGroup);

    // Grab the two vertical groove lines inside #willison-signal-feed-spool to scroll drum gently
    const spoolLines = [];
    const spoolChildren = feedSpool.querySelectorAll('line');
    for (let i = 0; i < spoolChildren.length; i++) {
      spoolLines.push(spoolChildren[i]);
    }

    refs = {
      sPlayhead, sSamples, sLines, links, pistons, contacts,
      railGroup, railLever, countValue, rulerSegs, rulerTicks, wlValue,
      travelling, conduitPulse, bracketPulse, anvilRing,
      countWinRing, wlWinRing, spoolLines,
    };

    stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    currentStep = 1;
    ready = true;
    draw(api, stepStarted, 0);
  }

  function step(n, api) {
    const clamped = Math.max(1, Math.min(3, Math.floor(Number(n) || 1)));
    currentStep = clamped;
    stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : stepStarted;
  }

  function draw(api, t) {
    if (!ready || !refs) return;
    const now = typeof t === 'number' && isFinite(t) ? Math.max(0, t) : 0;
    const sStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : stepStarted;
    const localT = Math.max(0, now - sStart);
    const phase = ((now % CYCLE) + CYCLE) % CYCLE;

    // 1. Recorder playhead & gently scrolling spool grooves
    const px = getPlayheadX(phase);
    setAttr(refs.sPlayhead, 'transform', `translate(${fmt(px)} 0)`);

    const scroll = getSpoolScroll(phase);
    for (let i = 0; i < refs.spoolLines.length; i++) {
      // Map neatly inside left drum face x = 39..59 (spacing 10 px)
      const base = i * 10;
      const pos = 39 + ((base + scroll) % 20);
      setAttr(refs.spoolLines[i], 'x1', fmt(pos));
      setAttr(refs.spoolLines[i], 'x2', fmt(pos));
    }

    // 2. S-chart live segments, stems, dots, and pulse rings
    const activeBeatIdx = phase < T_SCAN_END ? Math.min(N - 2, Math.floor(phase / BEAT)) : -1;
    for (let k = 0; k < N - 1; k++) {
      const ln = refs.sLines[k];
      if (phase < T_SCAN_END) {
        if (phase <= k * BEAT) {
          setAttr(ln, 'opacity', '0');
        } else if (phase < (k + 1) * BEAT) {
          const u = easeInOut(clamp((phase - k * BEAT) / (BEAT * 0.42), 0, 1));
          setAttr(ln, 'x2', fmt(lerp(xS(k), xS(k + 1), u)));
          setAttr(ln, 'y2', fmt(lerp(yS(S[k]), yS(S[k + 1]), u)));
          setAttr(ln, 'opacity', '1');
        } else {
          setAttr(ln, 'x2', fmt(xS(k + 1)));
          setAttr(ln, 'y2', fmt(yS(S[k + 1])));
          setAttr(ln, 'opacity', '1');
        }
      } else if (phase < T_HOLD2_END) {
        setAttr(ln, 'x2', fmt(xS(k + 1)));
        setAttr(ln, 'y2', fmt(yS(S[k + 1])));
        setAttr(ln, 'opacity', '1');
      } else if (phase < 9.55) {
        const fo = 1 - clamp((phase - T_HOLD2_END) / 0.5, 0, 1);
        setAttr(ln, 'x2', fmt(xS(k + 1)));
        setAttr(ln, 'y2', fmt(yS(S[k + 1])));
        setAttr(ln, 'opacity', fmt(fo));
      } else {
        setAttr(ln, 'opacity', '0');
      }
    }

    for (let i = 0; i < N; i++) {
      const sm = refs.sSamples[i];
      let reached = false;
      let pulse = 0;
      if (phase < T_SCAN_END) {
        const arriveT = i === 0 ? 0 : (i - 1) * BEAT + BEAT * 0.42;
        reached = phase >= arriveT - 0.02;
        if (phase >= arriveT && phase < arriveT + 0.36) {
          pulse = 1 - (phase - arriveT) / 0.36;
        }
      } else if (phase < T_HOLD2_END) {
        reached = true;
      } else {
        reached = phase < 9.3;
      }
      setAttr(sm.stem, 'stroke', reached ? 'var(--sk-blue-mid)' : 'var(--sk-pale-border)');
      setAttr(sm.dot, 'fill', reached ? 'var(--sk-blue-mid)' : 'var(--sk-pale)');
      if (pulse > 0.01) {
        setAttr(sm.ring, 'r', fmt(8 + (1 - pulse) * 10));
        setAttr(sm.ring, 'opacity', fmt(pulse * 0.75));
      } else {
        setAttr(sm.ring, 'opacity', '0');
      }
    }

    // 3. Moving threshold rail & mechanical toggle lever
    const railState = getRailThreshold(phase);
    const railTY = yP(railState.th) - yP(TH_LOW);
    setAttr(refs.railGroup, 'transform', `translate(0 ${fmt(railTY)})`);
    setAttr(refs.railLever, 'transform', `rotate(${fmt(railState.leverDeg)} 808 545)`);

    // 4. Difference links, drop packets, pistons, and rail contact lamps
    let activeCount = 0;
    let firstChecked = false;
    let countHitGlow = 0;
    const pistonFracs = [];

    for (let k = 0; k < N - 1; k++) {
      const beatStart = k * BEAT;
      let hFrac = 0;
      let linkOp = 0.22;
      let pktU = 0;

      if (phase < T_HOLD2_END) {
        if (phase >= beatStart + 0.16) {
          hFrac = easeOutCubic(clamp((phase - (beatStart + 0.16)) / 0.32, 0, 1));
        }
        if (phase >= beatStart + 0.12 && phase < beatStart + 0.56) {
          linkOp = 0.95;
          pktU = clamp((phase - (beatStart + 0.14)) / 0.32, 0, 1);
        } else if (phase >= beatStart + 0.56) {
          linkOp = 0.42;
        }
        if (phase >= beatStart + 0.48) firstChecked = true;
      } else if (phase < 9.45) {
        const retU = easeInOut(clamp((phase - T_HOLD2_END) / 0.4, 0, 1));
        hFrac = 1 - retU;
        linkOp = lerp(0.42, 0.22, retU);
      } else {
        hFrac = 0;
        linkOp = 0.22;
      }

      pistonFracs.push(hFrac);
      const lk = refs.links[k];
      setAttr(lk.grp, 'opacity', fmt(linkOp));
      if (pktU > 0.01 && pktU < 0.99) {
        const dropY = lerp(lk.yTop, yP(diffs[k] * hFrac) - (lk.yBot - lk.yTop) * 0.5, easeInOut(pktU));
        setAttr(lk.packet, 'y', fmt(dropY));
        setAttr(lk.packet, 'opacity', fmt(pktU < 0.85 ? 0.95 : (1 - pktU) / 0.15));
      } else {
        setAttr(lk.packet, 'opacity', '0');
      }

      const curH = diffs[k] * hFrac;
      const pxH = curH * PISTON_PX;
      const topY = PISTON_Y0 - pxH;
      const reachesRail = hFrac > 0.05 && curH >= railState.th - 0.03;
      if (reachesRail) activeCount++;

      // Piston geometry & state color (orange only when engaging the rail)
      const p = refs.pistons[k];
      setAttr(p.body, 'y', fmt(topY));
      setAttr(p.body, 'height', fmt(Math.max(0, pxH)));
      setAttr(p.body, 'fill', reachesRail ? 'var(--sk-accent-soft)' : 'var(--sk-pale)');

      const toneH = Math.max(0, pxH - 12);
      setAttr(p.tone, 'y', fmt(topY + 10));
      setAttr(p.tone, 'height', fmt(toneH));
      setAttr(p.tone, 'fill', reachesRail ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
      setAttr(p.tone, 'opacity', fmt(toneH > 2 ? 0.95 : 0));

      const capShow = pxH >= 10;
      setAttr(p.cap, 'y', fmt(topY + 2));
      setAttr(p.cap, 'fill', reachesRail ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setAttr(p.cap, 'opacity', capShow ? '1' : '0');

      const sealShow = pxH >= 20 ? 1 : 0;
      setAttr(p.sealL, 'y1', fmt(topY + 15));
      setAttr(p.sealL, 'y2', fmt(topY + 15));
      setAttr(p.sealL, 'opacity', sealShow);
      setAttr(p.sealR, 'y1', fmt(topY + 15));
      setAttr(p.sealR, 'y2', fmt(topY + 15));
      setAttr(p.sealR, 'opacity', sealShow);

      // Value digit centered inside the piston bar (fades in once bar tall enough)
      const lblOp = clamp((pxH - 28) / 14, 0, 1);
      setAttr(p.label, 'opacity', fmt(lblOp));

      // Contact limit switch lamp & plunger
      const c = refs.contacts[k];
      if (reachesRail && !c.wasActive && phase < T_HOLD2_END) {
        c.hitTime = now;
      }
      c.wasActive = reachesRail;

      // Subtle verification sweep at threshold 3 right after rail lift completes
      let checkPulse = 0;
      if (phase >= T_LIFT_END && phase < T_CHECK_END) {
        const ckT = T_LIFT_END + k * 0.1;
        if (phase >= ckT && phase < ckT + 0.24) {
          checkPulse = 1 - (phase - ckT) / 0.24;
        }
      }

      const justHit = (now - c.hitTime) >= 0 && (now - c.hitTime) < 0.45 ? 1 - (now - c.hitTime) / 0.45 : 0;
      if (justHit > countHitGlow) countHitGlow = justHit;

      const idleBreath = reachesRail ? 0.5 + 0.5 * Math.sin(now * 3.4 + k * 1.1) : 0;
      setAttr(c.plunger, 'y', reachesRail ? 548 : 552);
      setAttr(c.lamp, 'fill', reachesRail ? 'var(--sk-accent)' : 'var(--sk-pale-strong)');
      setAttr(c.housing, 'fill', reachesRail ? 'var(--sk-accent-soft)' : 'var(--sk-card)');

      if (justHit > 0.02) {
        setAttr(c.ring, 'r', fmt(6 + (1 - justHit) * 14));
        setAttr(c.ring, 'stroke', 'var(--sk-accent)');
        setAttr(c.ring, 'opacity', fmt(justHit * 0.9));
      } else if (checkPulse > 0.02) {
        setAttr(c.ring, 'r', fmt(6 + (1 - checkPulse) * 12));
        setAttr(c.ring, 'stroke', reachesRail ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        setAttr(c.ring, 'opacity', fmt(checkPulse * 0.8));
      } else if (reachesRail && phase >= T_SCAN_END && phase < T_HOLD2_END) {
        setAttr(c.ring, 'r', fmt(8 + idleBreath * 5));
        setAttr(c.ring, 'stroke', 'var(--sk-accent)');
        setAttr(c.ring, 'opacity', fmt(0.28 + idleBreath * 0.28));
      } else {
        setAttr(c.ring, 'opacity', '0');
      }
    }

    // Highlight active beat column lightly during scan
    if (activeBeatIdx >= 0 && phase < T_SCAN_END) {
      setAttr(refs.links[activeBeatIdx].vBar, 'stroke-width', 6);
    }
    for (let k = 0; k < N - 1; k++) {
      if (k !== activeBeatIdx) {
        setAttr(refs.links[k].vBar, 'stroke-width', 4.5);
      }
    }

    // Update live Count readout ("–" until beat 0 completes or during loop reset)
    if (!firstChecked || phase >= 9.25) {
      setText(refs.countValue, '–');
    } else {
      setText(refs.countValue, String(activeCount));
    }

    // Rail-lift transition cue on counter box
    if (phase >= T_HOLD1_END && phase < T_LIFT_END + 0.3) {
      const u = phase < T_LIFT_END ? (phase - T_HOLD1_END) / 0.6 : 1 - (phase - T_LIFT_END) / 0.3;
      setAttr(refs.countWinRing, 'opacity', fmt(clamp(u, 0, 1) * 0.8));
    } else if (countHitGlow > 0.02) {
      setAttr(refs.countWinRing, 'opacity', fmt(countHitGlow * 0.75));
    } else {
      setAttr(refs.countWinRing, 'opacity', '0');
    }

    // Signal conduit pulse (travels right tower -> counter)
    if (firstChecked && activeCount > 0 && phase < 9.25) {
      const pulsePhase = countHitGlow > 0.1
        ? clamp(1 - countHitGlow, 0, 1)
        : ((now * 0.62) % 1);
      const cx = lerp(CONDUIT_X0, CONDUIT_X1, easeInOut(pulsePhase));
      const op = pulsePhase < 0.12 ? pulsePhase / 0.12 : (pulsePhase > 0.88 ? (1 - pulsePhase) / 0.12 : 1);
      setAttr(refs.conduitPulse, 'cx', fmt(cx));
      setAttr(refs.conduitPulse, 'opacity', fmt(op * 0.92));
    } else {
      setAttr(refs.conduitPulse, 'opacity', '0');
    }

    // 5. Ruler segments, travelling differences, and WL readout (Steps 2 & 3)
    setAttr(refs.rulerTicks, 'opacity', currentStep === 1 ? 0 : 1);
    if (currentStep === 1) {
      lengthComplete = false;
      for (let k = 0; k < N - 1; k++) {
        setAttr(refs.rulerSegs[k].g, 'opacity', '0');
        setAttr(refs.travelling[k].g, 'opacity', '0');
      }
      setText(refs.wlValue, '–');
      setAttr(refs.bracketPulse, 'opacity', '0');
      setAttr(refs.anvilRing, 'opacity', '0');
      setAttr(refs.wlWinRing, 'opacity', '0');
      return;
    }

    // Steps 2 & 3: compute initial fill windows strictly from (now, sStart)
    let initAllDone = true;
    let initPartialWL = 0;
    let anyLandedNow = 0;
    let lastLockPulse = 0;

    for (let k = 0; k < N - 1; k++) {
      const win = getInitialLaunchWindow(k, sStart);
      const tok = refs.travelling[k];
      const seg = refs.rulerSegs[k];

      const initDone = now >= win.end;
      const initFlying = now >= win.start && now < win.end;
      if (!initDone) initAllDone = false;
      else initPartialWL += diffs[k];

      // Determine repeat waves after initial fill has completed
      let segOp = 0;
      let tokU = 0;
      let isProof = false;
      let srcHFrac = pistonFracs[k];

      if (!initDone) {
        segOp = currentStep === 3 ? 0.22 : 0;
        if (initFlying) {
          tokU = (now - win.start) / (win.end - win.start);
          srcHFrac = Math.max(0.85, pistonFracs[k]);
        }
      } else {
        // Already filled at least once
        const beatW0 = k * BEAT + 0.42;
        const beatW1 = beatW0 + 0.40;
        const proofW0 = 6.0 + k * 0.28;
        const proofW1 = proofW0 + 0.44;

        if (currentStep === 2) {
          // Step 2: ruler stays solidly locked at 7 forever! Repeat travelling copies prove it holds
          segOp = 1;
          if (phase >= beatW0 && phase < beatW1 && now >= win.end + 0.25) {
            tokU = (phase - beatW0) / (beatW1 - beatW0);
            isProof = true;
            srcHFrac = Math.max(0.85, pistonFracs[k]);
          } else if (phase >= proofW0 && phase < proofW1) {
            tokU = (phase - proofW0) / (proofW1 - proofW0);
            isProof = true;
            srcHFrac = 1;
          }
          // Landing settle flash on segment
          if (now >= win.end && now < win.end + 0.32) {
            anyLandedNow = Math.max(anyLandedNow, 1 - (now - win.end) / 0.32);
            if (k === N - 2) lastLockPulse = 1 - (now - win.end) / 0.32;
          } else if (phase >= proofW1 && phase < proofW1 + 0.28 && k === N - 2) {
            lastLockPulse = Math.max(lastLockPulse, (1 - (phase - proofW1) / 0.28) * 0.7);
          }
        } else {
          // Step 3: fresh loop fills ruler alongside count; stays locked solid through holds & rail lift
          if (phase < T_HOLD2_END) {
            if (now < win.end + 1.5) {
              // Just transitioned seamlessly from Step 2 hold or fresh finish
              segOp = 1;
            } else if (phase >= beatW1) {
              segOp = 1;
            } else {
              segOp = 0.22;
              if (phase >= beatW0 && phase < beatW1) {
                tokU = (phase - beatW0) / (beatW1 - beatW0);
                srcHFrac = Math.max(0.85, pistonFracs[k]);
              }
            }
            // Proof wave at threshold 3 while count holds at 1
            if (phase >= proofW0 && phase < proofW1) {
              tokU = (phase - proofW0) / (proofW1 - proofW0);
              isProof = true;
              srcHFrac = 1;
            }
            if (k === N - 2 && ((phase >= beatW1 && phase < beatW1 + 0.32) || (now >= win.end && now < win.end + 0.32))) {
              lastLockPulse = 1 - Math.min(
                phase >= beatW1 ? (phase - beatW1) / 0.32 : 1,
                now >= win.end ? (now - win.end) / 0.32 : 1
              );
            }
          } else {
            // Smooth soften back to ghost ready for the next replay loop
            const softU = clamp((phase - T_HOLD2_END) / 0.55, 0, 1);
            segOp = lerp(1, 0.22, softU);
          }
        }

        // Brief border highlight as a segment lands
        const justLandedInit = now >= win.end && now < win.end + 0.3;
        const justLandedRepeat = (phase >= beatW1 && phase < beatW1 + 0.24) || (phase >= proofW1 && phase < proofW1 + 0.24);
        setAttr(seg.rect, 'stroke', (justLandedInit || justLandedRepeat) ? 'var(--sk-blue-mid)' : 'var(--sk-blue-line)');
        setAttr(seg.rect, 'stroke-width', (justLandedInit || justLandedRepeat) ? 4 : 3);
      }

      setAttr(seg.g, 'opacity', fmt(segOp));
      applyTravellingBlock(tok, k, tokU, isProof, srcHFrac);
    }

    // WL readout: "–" until differences land, cumulative sum during fill, locked at 7 once complete
    let wlDone = false;
    if (lengthComplete || initAllDone) {
      lengthComplete = true;
      setText(refs.wlValue, String(totalWL));
      wlDone = true;
    } else {
      if (initPartialWL === 0) setText(refs.wlValue, '–');
      else setText(refs.wlValue, String(initPartialWL));
    }

    // Right 7-anvil stop & WL window feedback
    if (lastLockPulse > 0.02) {
      setAttr(refs.anvilRing, 'opacity', fmt(lastLockPulse * 0.9));
      setAttr(refs.wlWinRing, 'opacity', fmt(lastLockPulse * 0.8));
    } else if (anyLandedNow > 0.02) {
      setAttr(refs.anvilRing, 'opacity', '0');
      setAttr(refs.wlWinRing, 'opacity', fmt(anyLandedNow * 0.45));
    } else {
      setAttr(refs.anvilRing, 'opacity', '0');
      setAttr(refs.wlWinRing, 'opacity', '0');
    }

    // Steady bracket pulse into WL box whenever sum = 7 is held
    if (wlDone) {
      const bp = ((now * 0.46 + 0.35) % 1);
      const bx = lerp(BRACKET_X0, BRACKET_X1, easeInOut(bp));
      const bop = bp < 0.14 ? bp / 0.14 : (bp > 0.86 ? (1 - bp) / 0.14 : 1);
      setAttr(refs.bracketPulse, 'cx', fmt(bx));
      setAttr(refs.bracketPulse, 'opacity', fmt(bop * 0.85));
    } else {
      setAttr(refs.bracketPulse, 'opacity', '0');
    }
  }

  function dispose() {
    ready = false;
    lengthComplete = false;
    refs = null;
    attrCache = null;
    S = [];
    N = 0;
    diffs = [];
    cum = [];
    totalWL = 0;
  }

  return { setup, step, draw, dispose };
})());

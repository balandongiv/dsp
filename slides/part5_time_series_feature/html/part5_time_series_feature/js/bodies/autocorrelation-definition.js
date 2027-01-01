(function () {
  'use strict';

  const SLIDE_ID = 'autocorrelation-definition';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Exact teaching sequence from slide text: +1, -1, +1, -1
  const SEQ = [1, -1, 1, -1];
  const N = SEQ.length;
  const MAX_LAG = N - 1;
  const TOTAL_COLS = N + MAX_LAG; // 7 columns: 0..6

  // Shared coordinate mapping functions (exact match to scene.svg.js geometry)
  const X0 = 468;
  const PITCH = 120;
  const UPPER_Y = 290;
  const LOWER_Y = 468;
  const TOOTH_AMP = 44;
  const TOOTH_W = 48;
  const TOOTH_COLLAR_W = 56;
  const LANE_FLOOR_Y = 406;
  const LANE_BOT_Y = 411;
  const CHUTE_START_X = 1234;
  const CHUTE_END_X = 1320;
  const CHUTE_END_Y = 418;
  const CHUTE_LEN = Math.hypot(CHUTE_END_X - CHUTE_START_X, CHUTE_END_Y - LANE_FLOOR_Y);
  const CHUTE_DEG = Math.atan2(CHUTE_END_Y - LANE_FLOOR_Y, CHUTE_END_X - CHUTE_START_X) * (180 / Math.PI);

  const TILE_W = 50;
  const TILE_H = 50;
  const PAN_FLOOR_Y = 428;
  const PAN_CENTER_X = 1420;
  const SCALE_REST_Y = 412;
  const SCALE_RANGE = 76; // y=+1 -> 336 (-76), y=0 -> 412 (0), y=-1 -> 488 (+76)

  const SPRING_X = 1419;
  const SPRING_TOP_REST = 439;
  const SPRING_BOT = 539;
  const SPRING_REST_H = SPRING_BOT - SPRING_TOP_REST;

  const WHEEL_CENTERS = [
    { x: 450, y: 537 },
    { x: 650, y: 537 },
    { x: 850, y: 537 },
  ];
  const WHEEL_R = 7;

  const CHUTE_ROLLERS = [
    { x: 1246, y: 413 },
    { x: 1268, y: 416.2 },
    { x: 1290, y: 419.4 },
    { x: 1312, y: 422.6 },
  ];
  const ROLLER_R = 4;

  const TRANSITION_DUR = 0.45;
  const EXIT_FADE_DUR = 0.28;

  // Mapping helpers
  function colToX(col) {
    return X0 + col * PITCH;
  }

  function lagToDx(lag) {
    return lag * PITCH;
  }

  function avgToDy(avg) {
    return -SCALE_RANGE * avg;
  }

  function upperTipY(val) {
    return UPPER_Y - val * TOOTH_AMP;
  }

  function lowerTipY(val) {
    return LOWER_Y - val * TOOTH_AMP;
  }

  // Exact overlap computation from SEQ
  function computeLagData(lag) {
    const pairs = [];
    let sum = 0;
    for (let col = 0; col < N; col++) {
      const lowIdx = col - lag;
      if (lowIdx >= 0 && lowIdx < N) {
        const u = SEQ[col];
        const l = SEQ[lowIdx];
        const p = u * l;
        sum += p;
        pairs.push({ col, upper: u, lower: l, product: p });
      }
    }
    const count = pairs.length;
    const avg = count > 0 ? sum / count : 0;
    return { lag, pairs, count, sum, avg };
  }

  const LAG_DATA = [];
  for (let lag = 0; lag <= MAX_LAG; lag++) {
    LAG_DATA.push(computeLagData(lag));
  }

  // Pan slot left-edge X positions centered around PAN_CENTER_X (1420), inside floor 1342..1498
  function getPanSlotLefts(count) {
    if (count === 1) return [PAN_CENTER_X - TILE_W / 2]; // 1395
    if (count === 2) return [PAN_CENTER_X - 56, PAN_CENTER_X + 6]; // 1364, 1426 (12 px gap)
    if (count === 3) return [1342, 1395, 1448]; // 3 px gap, exact 1342..1498
    return [1342, 1377, 1412, 1447]; // 4 tiles neatly overlapped card deck, 1342..1497
  }

  // Timing & math helpers
  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function easeInOutCubic(t) {
    const u = clamp(t, 0, 1);
    return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  }

  function easeOutCubic(t) {
    const u = clamp(t, 0, 1);
    return 1 - Math.pow(1 - u, 3);
  }

  function springSettle(u) {
    if (u <= 0) return 0;
    if (u >= 1) return 1;
    // Normalized underdamped response (~6% overshoot)
    return 1 - Math.exp(-5.4 * u) * Math.cos(6.1 * u) * (1 - u * 0.03);
  }

  function formatAvg(val) {
    if (Math.abs(val) < 1e-6) return '0';
    const mag = Math.abs(val);
    const numStr = Math.abs(mag - Math.round(mag)) < 1e-6 ? String(Math.round(mag)) : mag.toFixed(1);
    return (val > 0 ? '+' : '\u2212') + numStr;
  }

  function dropLen(startX, slotCenterX) {
    const flat = CHUTE_START_X - startX;
    const drop = Math.hypot(slotCenterX - CHUTE_END_X, PAN_FLOOR_Y - CHUTE_END_Y);
    return { flat, chute: CHUTE_LEN, drop, total: flat + CHUTE_LEN + drop };
  }

  // Evaluate rolling tile position along conveyor -> sloped chute -> ballistic drop
  function evalTilePose(startX, slotLeftX, progress, currentScaleDy) {
    const slotCenterX = slotLeftX + TILE_W / 2;
    const dists = dropLen(startX, slotCenterX);
    const s = clamp(progress, 0, 1) * dists.total;
    if (s <= dists.flat) {
      return { cx: startX + s, bottomY: LANE_FLOOR_Y, rotDeg: 0, rollerPos: s };
    }
    const s2 = s - dists.flat;
    if (s2 <= dists.chute) {
      const f = s2 / dists.chute;
      return {
        cx: CHUTE_START_X + (CHUTE_END_X - CHUTE_START_X) * f,
        bottomY: LANE_FLOOR_Y + (CHUTE_END_Y - LANE_FLOOR_Y) * f,
        rotDeg: CHUTE_DEG * Math.min(1, f * 3.5),
        rollerPos: s,
      };
    }
    const u = clamp((s2 - dists.chute) / dists.drop, 0, 1);
    const targetY = PAN_FLOOR_Y + currentScaleDy * (u * u);
    const cx = CHUTE_END_X + (slotCenterX - CHUTE_END_X) * u;
    const bottomY = CHUTE_END_Y + (targetY - CHUTE_END_Y) * Math.pow(u, 2.05);
    const rotDeg = CHUTE_DEG * (1 - easeOutCubic(u));
    return { cx, bottomY, rotDeg, rollerPos: s };
  }

  // SVG element builder + cached attribute setter
  function makeEl(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        el.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  const attrCache = new WeakMap();
  function setAttr(el, name, value) {
    if (!el) return;
    const str = String(value);
    let rec = attrCache.get(el);
    if (!rec) {
      rec = Object.create(null);
      attrCache.set(el, rec);
    }
    if (rec[name] === str) return;
    rec[name] = str;
    el.setAttribute(name, str);
  }

  function setText(el, value) {
    if (!el) return;
    const str = String(value);
    let rec = attrCache.get(el);
    if (!rec) {
      rec = Object.create(null);
      attrCache.set(el, rec);
    }
    if (rec.__text === str) return;
    rec.__text = str;
    el.textContent = str;
  }

  function findResultText(root) {
    const candidates = [
      `#${SLIDE_ID}-result`,
      `#${SLIDE_ID}-result-value`,
      `#${SLIDE_ID}-result-text`,
      `#${SLIDE_ID}-average-value`,
      `#${SLIDE_ID}-avg-value`,
      `#${SLIDE_ID}-pair-average-value`,
      `#${SLIDE_ID}-readout`,
      `#${SLIDE_ID}-value`,
    ];
    for (let i = 0; i < candidates.length; i++) {
      const node = root.querySelector(candidates[i]);
      if (node) {
        if (node.tagName && node.tagName.toLowerCase() === 'text') return node;
        const inner = node.querySelector('text');
        if (inner) return inner;
      }
    }
    const allTexts = root.querySelectorAll('text');
    for (let i = 0; i < allTexts.length; i++) {
      const txt = (allTexts[i].textContent || '').trim();
      if (txt === '\u2013' || txt === '\u2014') return allTexts[i];
    }
    return null;
  }

  // Create one machined flat comb tooth
  function buildTooth(parent, x, spineY, val, isUpper) {
    const g = makeEl('g', {}, parent);
    const bodyY = val === 1 ? spineY - TOOTH_AMP : spineY - 1;
    const bodyH = TOOTH_AMP + 1;
    const fill = isUpper ? 'var(--sk-pale-strong)' : 'var(--sk-card)';
    const collarFill = isUpper ? 'var(--sk-blue-band)' : 'var(--sk-blue-mid)';

    const body = makeEl(
      'rect',
      {
        x: x - TOOTH_W / 2,
        y: bodyY,
        width: TOOTH_W,
        height: bodyH,
        rx: 8,
        fill,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linejoin': 'round',
      },
      g
    );

    // Subtle second flat face strip (textbook hand)
    makeEl(
      'rect',
      {
        x: x - TOOTH_W / 2 + 5,
        y: bodyY + 6,
        width: 7,
        height: bodyH - 12,
        rx: 3,
        fill: 'var(--sk-pale)',
        opacity: isUpper ? 0.9 : 0.85,
      },
      g
    );

    // Crisp engraved + or - sign (geometric bars, no text collision)
    const signY = val === 1 ? spineY - 25 : spineY + 25;
    makeEl(
      'line',
      {
        x1: x - 8,
        y1: signY,
        x2: x + 8,
        y2: signY,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      },
      g
    );
    if (val === 1) {
      makeEl(
        'line',
        {
          x1: x,
          y1: signY - 8,
          x2: x,
          y2: signY + 8,
          stroke: 'var(--sk-navy)',
          'stroke-width': 3.5,
          'stroke-linecap': 'round',
        },
        g
      );
    }

    // Flange collar mounting tooth onto spine
    makeEl(
      'rect',
      {
        x: x - TOOTH_COLLAR_W / 2,
        y: spineY - 7,
        width: TOOTH_COLLAR_W,
        height: 14,
        rx: 3,
        fill: collarFill,
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        'stroke-linejoin': 'round',
      },
      g
    );
    makeEl(
      'circle',
      { cx: x, cy: spineY, r: 2.8, fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 1.5 },
      g
    );

    return { g, body, baseFill: fill };
  }

  // Create one embossed product tile (+1 blue or -1 orange), origin at top-left (0, 0)
  function buildTile(parent) {
    const g = makeEl('g', { opacity: 0 }, parent);
    const rect = makeEl(
      'rect',
      {
        x: 0,
        y: 0,
        width: TILE_W,
        height: TILE_H,
        rx: 8,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3,
        'stroke-linejoin': 'round',
      },
      g
    );
    const inner = makeEl(
      'rect',
      {
        x: 4,
        y: 4,
        width: TILE_W - 8,
        height: TILE_H - 8,
        rx: 5,
        fill: 'none',
        stroke: 'var(--sk-pale)',
        'stroke-width': 1.5,
        opacity: 0.4,
      },
      g
    );
    const text = makeEl(
      'text',
      {
        x: TILE_W / 2,
        y: 39,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-weight': '650',
        'font-size': '40',
        'letter-spacing': '-1.5',
        fill: 'var(--sk-card)',
      },
      g
    );
    text.textContent = '+1';
    return { g, rect, inner, text, val: 0 };
  }

  function applyTileSign(tile, val) {
    if (tile.val === val) return;
    tile.val = val;
    if (val >= 0) {
      setAttr(tile.rect, 'fill', 'var(--sk-blue-mid)');
      setAttr(tile.inner, 'stroke', 'var(--sk-pale)');
      setAttr(tile.inner, 'opacity', 0.4);
      setText(tile.text, '+1');
    } else {
      setAttr(tile.rect, 'fill', 'var(--sk-accent)');
      setAttr(tile.inner, 'stroke', 'var(--sk-accent-soft)');
      setAttr(tile.inner, 'opacity', 0.48);
      setText(tile.text, '\u22121');
    }
  }

  // Create one mechanical press jaw station for an upper column (0..3)
  function buildPressJaw(parent, col) {
    const x = colToX(col);
    const g = makeEl('g', { opacity: 0 }, parent);

    // Upper sign-link dashed guide from tooth into press ram
    const upperLink = makeEl(
      'line',
      {
        x1: x,
        y1: UPPER_Y + 7,
        x2: x,
        y2: 342,
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': 3,
        'stroke-dasharray': '5 4',
        opacity: 0,
      },
      g
    );

    // Lower sign-link dashed guide from tooth up to conveyor anvil
    const lowerLink = makeEl(
      'line',
      {
        x1: x,
        y1: LANE_BOT_Y,
        x2: x,
        y2: LOWER_Y - 7,
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': 3,
        'stroke-dasharray': '5 4',
        opacity: 0,
      },
      g
    );

    // Moving upper die platen (open: bottom y=346, clears upper -1 tooth at 334; closed: bottom y=356)
    const ram = makeEl('g', { transform: 'translate(0 0)' }, g);
    const ramPlate = makeEl(
      'rect',
      {
        x: x - 29,
        y: 339,
        width: 58,
        height: 7,
        rx: 3,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2.5,
        'stroke-linejoin': 'round',
      },
      ram
    );
    makeEl(
      'rect',
      { x: x - 18, y: 346, width: 36, height: 3, rx: 1, fill: 'var(--sk-blue-band)' },
      ram
    );

    // Subtle anvil mark on track floor beneath tile
    const anvil = makeEl(
      'rect',
      {
        x: x - 29,
        y: LANE_FLOOR_Y,
        width: 58,
        height: 5,
        rx: 2,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2,
        opacity: 0.9,
      },
      g
    );

    return { g, ram, ramPlate, anvil, upperLink, lowerLink, x };
  }

  // Create column alignment guide & soft overlap highlight band
  function buildColGuide(parent, col) {
    const x = colToX(col);
    const band = makeEl(
      'rect',
      {
        x: x - 36,
        y: 244,
        width: 72,
        height: 270,
        rx: 12,
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
        opacity: 0,
      },
      parent
    );
    const line = makeEl(
      'line',
      {
        x1: x,
        y1: 244,
        x2: x,
        y2: 514,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2,
        'stroke-dasharray': '6 6',
        opacity: 0,
      },
      parent
    );
    return { band, line, x };
  }

  // Create hollow dashed unpaired column slot on the product lane
  function buildUnpairedMark(parent, col) {
    const x = colToX(col);
    const g = makeEl('g', { opacity: 0 }, parent);
    const stem = makeEl(
      'line',
      {
        x1: x,
        y1: 334,
        x2: x,
        y2: 356,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2.5,
        'stroke-dasharray': '5 5',
      },
      g
    );
    const slot = makeEl(
      'rect',
      {
        x: x - TILE_W / 2 + 2,
        y: LANE_FLOOR_Y - TILE_H + 2,
        width: TILE_W - 4,
        height: TILE_H - 4,
        rx: 8,
        fill: 'var(--sk-card)',
        'fill-opacity': 0.55,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2.5,
        'stroke-dasharray': '7 5',
      },
      g
    );
    // Crisp open minus-dash inside to signify "no partner / no product"
    makeEl(
      'line',
      {
        x1: x - 9,
        y1: LANE_FLOOR_Y - TILE_H / 2,
        x2: x + 9,
        y2: LANE_FLOOR_Y - TILE_H / 2,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 3,
        'stroke-linecap': 'round',
      },
      g
    );
    return { g, stem, slot, x };
  }

  // Build rail detent socket notches at lags 0..3
  function buildDetent(parent, lag) {
    const x = colToX(lag);
    const g = makeEl('g', {}, parent);
    const socket = makeEl(
      'path',
      {
        d: `M${x - 8} 544 L${x - 5} 549.5 L${x + 5} 549.5 L${x + 8} 544 Z`,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 2,
        'stroke-linejoin': 'round',
      },
      g
    );
    makeEl(
      'line',
      { x1: x, y1: 550, x2: x, y2: 555, stroke: 'var(--sk-blue-line)', 'stroke-width': 2.5 },
      g
    );
    return socket;
  }

  // Build exact accordion spring path matching rest SVG coordinates
  function buildSpringPath(dy) {
    const yTop = SPRING_TOP_REST + dy;
    const h = SPRING_BOT - yTop;
    const amp = clamp(22 + (SPRING_REST_H - h) * 0.05, 19, 27);
    const xR = (SPRING_X + amp).toFixed(1);
    const xL = (SPRING_X - amp).toFixed(1);
    const y1 = (yTop + h * 0.125).toFixed(1);
    const y2 = (yTop + h * 0.375).toFixed(1);
    const y3 = (yTop + h * 0.625).toFixed(1);
    const y4 = (yTop + h * 0.875).toFixed(1);
    return `M${SPRING_X} ${yTop.toFixed(1)} L${xR} ${y1} L${xL} ${y2} L${xR} ${y3} L${xL} ${y4} L${SPRING_X} ${SPRING_BOT}`;
  }

  // Persistent DOM & state references
  let dom = null;
  let currentStep = 1;
  let stepStartTime = 0;
  let lastT = 0;
  let currentDx = 0;
  let currentScaleDy = 0;
  let currentAvgText = '\u2013';

  // Smooth step-change snapshot
  let transActive = false;
  let transStart = 0;
  let transFromDx = 0;
  let transFromDy = 0;
  let exitTiles = null; // { lag, startTime }

  // Reusable per-frame pose buffers (zero allocation in draw)
  const rollingTileSpecs = [];
  const panTileSpecs = [];

  function clearGroup(el) {
    if (!el) return;
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  function clearSpecs() {
    rollingTileSpecs.length = 0;
    panTileSpecs.length = 0;
  }

  // Compute timeline for a single lag beat (press -> roll rightmost-first -> weigh -> hold -> exit)
  function evalLagBeat(localT, lag, cfg) {
    const data = LAG_DATA[lag];
    const slotLefts = getPanSlotLefts(data.count);
    const pairs = data.pairs;
    const tPressStart = cfg.pressStart;
    const tPressEnd = cfg.pressEnd;
    const rollSpeed = cfg.rollSpeed;
    const stagger = cfg.stagger;
    const tWeighDur = cfg.weighDur;
    const tExitStart = cfg.exitStart;
    const tExitEnd = cfg.exitEnd;

    // Order rightmost overlapping pair first so tiles never overtake/collide
    let maxLand = tPressEnd;
    const timings = new Array(pairs.length);
    for (let k = 0; k < pairs.length; k++) {
      const idx = pairs.length - 1 - k; // rightmost first
      const pair = pairs[idx];
      const slotIdx = idx; // keeps horizontal order in pan matching comb order
      const startX = colToX(pair.col);
      const slotLeftX = slotLefts[slotIdx];
      const d = dropLen(startX, slotLeftX + TILE_W / 2);
      const tStart = tPressEnd + k * stagger;
      const tLand = tStart + d.total / rollSpeed;
      if (tLand > maxLand) maxLand = tLand;
      timings[idx] = { pair, startX, slotLeftX, slotIdx, tStart, tLand };
    }

    const tWeighStart = maxLand + 0.02;
    const tWeighEnd = tWeighStart + tWeighDur;

    // Determine press jaw closure (0 open .. 1 closed)
    let pressFrac = 0;
    let pressLinksOp = 0;
    if (localT >= tPressStart && localT < tPressEnd) {
      const u = (localT - tPressStart) / (tPressEnd - tPressStart);
      if (u < 0.42) {
        pressFrac = easeOutCubic(u / 0.42);
      } else if (u < 0.72) {
        pressFrac = 1;
      } else {
        pressFrac = 1 - easeInOutCubic((u - 0.72) / 0.28);
      }
      pressLinksOp = pressFrac;
    }

    // Impact bounce impulses on pan at each landing
    let bounceDy = 0;
    for (let i = 0; i < timings.length; i++) {
      const dtLand = localT - timings[i].tLand;
      if (dtLand >= 0 && dtLand < 0.65) {
        bounceDy += 5.5 * Math.exp(-9 * dtLand) * Math.sin(24 * dtLand);
      }
    }

    // Scale height dy and readout text
    const targetDy = avgToDy(data.avg);
    let scaleDy = bounceDy;
    let avgShown = '\u2013';
    let avgVal = null;
    if (localT >= tWeighStart && localT < tExitStart) {
      const wu = clamp((localT - tWeighStart) / tWeighDur, 0, 1);
      scaleDy = targetDy * springSettle(wu) + bounceDy * (1 - wu);
      if (wu >= 0.45) {
        avgShown = formatAvg(data.avg);
        avgVal = data.avg;
      }
    } else if (localT >= tExitStart) {
      const eu = easeInOutCubic((localT - tExitStart) / (tExitEnd - tExitStart));
      scaleDy = targetDy * (1 - eu);
      if (eu < 0.28) {
        avgShown = formatAvg(data.avg);
        avgVal = data.avg;
      }
    }

    // Exit fade for landed tiles
    let panFade = 1;
    if (localT >= tExitStart) {
      panFade = 1 - easeOutCubic((localT - tExitStart) / Math.min(0.32, tExitEnd - tExitStart));
    }

    // Chute roller accumulated travel
    let rollerTravel = 0;
    for (let i = 0; i < timings.length; i++) {
      const tm = timings[i];
      if (localT >= tm.tStart) {
        const p = clamp((localT - tm.tStart) / (tm.tLand - tm.tStart), 0, 1);
        const pose = evalTilePose(tm.startX, tm.slotLeftX, p, scaleDy);
        const flatDist = CHUTE_START_X - tm.startX;
        if (pose.rollerPos > flatDist) {
          rollerTravel += Math.min(pose.rollerPos - flatDist, CHUTE_LEN + TILE_W);
        }
      }
    }

    // Fill rollingTileSpecs & panTileSpecs
    for (let i = 0; i < timings.length; i++) {
      const tm = timings[i];
      const { pair, startX, slotLeftX, slotIdx, tStart, tLand } = tm;

      if (localT >= tPressStart + 0.08 && localT < tLand) {
        let opacity = 1;
        let scaleY = 1;
        let cx = startX;
        let bottomY = LANE_FLOOR_Y;
        let rotDeg = 0;
        if (localT < tPressEnd) {
          const sp = clamp((localT - (tPressStart + 0.08)) / (tPressEnd - (tPressStart + 0.08)) * 1.9, 0, 1);
          scaleY = 0.2 + 0.8 * easeOutCubic(sp);
          opacity = Math.min(1, sp * 1.4);
        } else if (localT >= tStart) {
          const p = clamp((localT - tStart) / (tLand - tStart), 0, 1);
          const pose = evalTilePose(startX, slotLeftX, p, scaleDy);
          cx = pose.cx;
          bottomY = pose.bottomY;
          rotDeg = pose.rotDeg;
        }
        rollingTileSpecs.push({
          val: pair.product,
          cx,
          bottomY,
          rotDeg,
          scaleY,
          opacity,
        });
      } else if (localT >= tLand && panFade > 0.01) {
        panTileSpecs[slotIdx] = {
          val: pair.product,
          x: slotLeftX,
          y: PAN_FLOOR_Y - TILE_H,
          opacity: panFade,
        };
      }
    }

    return {
      pressFrac,
      pressLinksOp,
      scaleDy,
      avgShown,
      avgVal,
      rollerTravel,
      activePairs: pairs,
    };
  }

  function step1State(elapsed) {
    // 8.0 s cycle: only the combs glide smoothly across integer lags 0 -> 1 -> 2 -> 3 -> 0
    const cycle = 8.0;
    const ph = ((elapsed % cycle) + cycle) % cycle;
    const slot = Math.floor(ph / 2.0);
    const local = ph - slot * 2.0;
    const nextLag = (slot + 1) % 4;
    let lagPos = slot;
    if (local > 1.45) {
      const u = easeInOutCubic((local - 1.45) / 0.55);
      lagPos = slot + (nextLag - slot) * u;
    }
    return {
      dx: lagToDx(lagPos),
      scaleDy: 0,
      avgShown: '\u2013',
      avgVal: null,
      showProducts: false,
      pressFrac: 0,
      pressLinksOp: 0,
      rollerTravel: 0,
      lockedLag: Math.abs(lagPos - Math.round(lagPos)) < 0.04 ? Math.round(lagPos) : -1,
      activePairs: null,
    };
  }

  function step2State(elapsed) {
    // 8.0 s cycle at lag 1: press 3 orange -1 tiles, roll, weigh -> -1, hold 3.5 s, exit cleanly
    const cycle = 8.0;
    const ph = ((elapsed % cycle) + cycle) % cycle;
    const beat = evalLagBeat(ph, 1, {
      pressStart: 0.55,
      pressEnd: 1.25,
      rollSpeed: 600,
      stagger: 0.22,
      weighDur: 0.65,
      exitStart: 7.20,
      exitEnd: 7.95,
    });
    return {
      dx: lagToDx(1),
      scaleDy: beat.scaleDy,
      avgShown: beat.avgShown,
      avgVal: beat.avgVal,
      showProducts: true,
      pressFrac: beat.pressFrac,
      pressLinksOp: beat.pressLinksOp,
      rollerTravel: beat.rollerTravel,
      lockedLag: 1,
      activePairs: beat.activePairs,
    };
  }

  function step3State(elapsed) {
    // 9.8 s cycle: shift lag 1 (-1) -> lag 2 (+1), holding finished lag 2 for 2.54 s
    const cycle = 9.8;
    const cycIdx = Math.floor(Math.max(0, elapsed) / cycle);
    const ph = ((elapsed % cycle) + cycle) % cycle;

    if (ph < 4.5) {
      let dx = lagToDx(1);
      if (ph < 0.45 && cycIdx > 0) {
        dx = lagToDx(2 + (1 - 2) * easeInOutCubic(ph / 0.45));
      }
      const beat = evalLagBeat(ph, 1, {
        pressStart: 0.45,
        pressEnd: 0.90,
        rollSpeed: 720,
        stagger: 0.18,
        weighDur: 0.55,
        exitStart: 4.18,
        exitEnd: 4.50,
      });
      return {
        dx,
        scaleDy: beat.scaleDy,
        avgShown: beat.avgShown,
        avgVal: beat.avgVal,
        showProducts: true,
        pressFrac: beat.pressFrac,
        pressLinksOp: beat.pressLinksOp,
        rollerTravel: beat.rollerTravel,
        lockedLag: Math.abs(dx / PITCH - 1) < 0.04 ? 1 : -1,
        activePairs: beat.activePairs,
      };
    }

    const p2 = ph - 4.5;
    let dx = lagToDx(2);
    if (p2 < 0.65) {
      dx = lagToDx(1 + easeInOutCubic(p2 / 0.65));
    }
    const beat = evalLagBeat(p2, 2, {
      pressStart: 0.65,
      pressEnd: 1.10,
      rollSpeed: 720,
      stagger: 0.20,
      weighDur: 0.50,
      exitStart: 5.0,
      exitEnd: 5.30,
    });
    return {
      dx,
      scaleDy: beat.scaleDy,
      avgShown: beat.avgShown,
      avgVal: beat.avgVal,
      showProducts: true,
      pressFrac: beat.pressFrac,
      pressLinksOp: beat.pressLinksOp,
      rollerTravel: beat.rollerTravel,
      lockedLag: Math.abs(dx / PITCH - 2) < 0.04 ? 2 : -1,
      activePairs: beat.activePairs,
    };
  }

  function step4State(elapsed) {
    // 10.0 s continuous sweep across all integer lags 0 -> 1 -> 2 -> 3 (2.5 s each)
    const beatDur = 2.5;
    const cycle = beatDur * 4;
    const cycIdx = Math.floor(Math.max(0, elapsed) / cycle);
    const ph = ((elapsed % cycle) + cycle) % cycle;
    const lag = Math.min(3, Math.floor(ph / beatDur));
    const local = ph - lag * beatDur;
    const prevLag = lag === 0 ? (cycIdx > 0 ? 3 : 0) : lag - 1;
    const glideDur = lag === 0 && cycIdx > 0 ? 0.42 : 0.34;

    let dx = lagToDx(lag);
    if (local < glideDur && prevLag !== lag) {
      dx = lagToDx(prevLag + (lag - prevLag) * easeInOutCubic(local / glideDur));
    }

    const beat = evalLagBeat(local, lag, {
      pressStart: glideDur,
      pressEnd: glideDur + 0.24,
      rollSpeed: 1200,
      stagger: 0.10,
      weighDur: 0.36,
      exitStart: 2.22,
      exitEnd: 2.50,
    });

    return {
      dx,
      scaleDy: beat.scaleDy,
      avgShown: beat.avgShown,
      avgVal: beat.avgVal,
      showProducts: true,
      pressFrac: beat.pressFrac,
      pressLinksOp: beat.pressLinksOp,
      rollerTravel: beat.rollerTravel,
      lockedLag: Math.abs(dx / PITCH - lag) < 0.04 ? lag : -1,
      activePairs: beat.activePairs,
    };
  }

  function computeState(stepNum, elapsed) {
    clearSpecs();
    if (stepNum === 1) return step1State(elapsed);
    if (stepNum === 2) return step2State(elapsed);
    if (stepNum === 3) return step3State(elapsed);
    return step4State(elapsed);
  }

  Scene.register(SLIDE_ID, {
    setup(api) {
      const root = api.slide;
      if (!root) return;

      const q = (id) => root.querySelector(`#${SLIDE_ID}-${id}`);

      const colGuidesG = q('col-guides');
      const unpairedG = q('unpaired-marks');
      const detentsG = q('lag-detents');
      const fixedTeethG = q('fixed-teeth');
      const shiftedTeethG = q('shifted-teeth');
      const pressJawsG = q('press-jaws');
      const rollingTilesG = q('rolling-tiles');
      const panTilesG = q('pan-tiles');

      clearGroup(colGuidesG);
      clearGroup(unpairedG);
      clearGroup(detentsG);
      clearGroup(fixedTeethG);
      clearGroup(shiftedTeethG);
      clearGroup(pressJawsG);
      clearGroup(rollingTilesG);
      clearGroup(panTilesG);

      // Build repeated parts from SEQ once
      const colGuides = [];
      const unpairedMarks = [];
      for (let col = 0; col < TOTAL_COLS; col++) {
        colGuides.push(buildColGuide(colGuidesG, col));
        unpairedMarks.push(buildUnpairedMark(unpairedG, col));
      }

      const detents = [];
      for (let lag = 0; lag <= MAX_LAG; lag++) {
        detents.push(buildDetent(detentsG, lag));
      }

      const fixedTeeth = [];
      const shiftedTeeth = [];
      const pressJaws = [];
      for (let i = 0; i < N; i++) {
        const x = colToX(i);
        fixedTeeth.push(buildTooth(fixedTeethG, x, UPPER_Y, SEQ[i], true));
        shiftedTeeth.push(buildTooth(shiftedTeethG, x, LOWER_Y, SEQ[i], false));
        pressJaws.push(buildPressJaw(pressJawsG, i));
      }

      const rollingTiles = [];
      const panTiles = [];
      for (let i = 0; i < N; i++) {
        rollingTiles.push(buildTile(rollingTilesG));
        panTiles.push(buildTile(panTilesG));
      }

      dom = {
        carriage: q('carriage'),
        detentTab: q('detent-tab'),
        wheels: [q('wheel-1'), q('wheel-2'), q('wheel-3')],
        rollers: [q('chute-roller-1'), q('chute-roller-2'), q('chute-roller-3'), q('chute-roller-4')],
        scaleAssembly: q('scale-assembly'),
        scaleSpring: q('scale-spring'),
        pointerHead: q('pointer-head'),
        tickPlus1: q('tick-plus1'),
        tickZero: q('tick-zero'),
        tickMinus1: q('tick-minus1'),
        upperZero: q('upper-zero'),
        lowerZero: q('lower-zero'),
        resultEl: findResultText(root),
        colGuides,
        unpairedMarks,
        detents,
        fixedTeeth,
        shiftedTeeth,
        pressJaws,
        rollingTiles,
        panTiles,
      };

      currentStep = 1;
      stepStartTime = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      lastT = stepStartTime;
      currentDx = 0;
      currentScaleDy = 0;
      currentAvgText = '\u2013';
      transActive = false;
      exitTiles = null;

      this.draw(api, stepStartTime, 0);
    },

    step(n, api) {
      const nextStep = clamp(n | 0, 1, 4);
      const started = api && typeof api.stepStarted === 'number' ? api.stepStarted : lastT;

      if (nextStep === currentStep && started === stepStartTime) return;

      // Capture live visual state so transitions glide smoothly without jump
      if (lastT > 0.001 && nextStep !== currentStep) {
        transActive = true;
        transStart = started;
        transFromDx = currentDx;
        transFromDy = currentScaleDy;
        if (currentStep >= 2 && nextStep === 1) {
          exitTiles = { startTime: started, lag: Math.round(currentDx / PITCH) };
        } else {
          exitTiles = null;
        }
      } else {
        transActive = false;
        exitTiles = null;
      }

      currentStep = nextStep;
      stepStartTime = started;
    },

    draw(api, t, dt) {
      if (!dom) return;

      const time = typeof t === 'number' && isFinite(t) ? t : 0;
      const started = api && typeof api.stepStarted === 'number' ? api.stepStarted : stepStartTime;
      const elapsed = Math.max(0, time - started);
      lastT = time;

      const st = computeState(currentStep, elapsed);

      // Gentle continuous ambient breathing (zero-drift spring & dashed datum lines)
      const idleBreath = Math.sin(time * 2.15) * 1.1;
      const dashOffset = -(time * 12).toFixed(1);

      // Blend smoothly from prior step snapshot if active and time moves forward
      let dx = st.dx;
      let scaleDy = st.scaleDy + idleBreath;
      if (transActive && time >= transStart && time - transStart < TRANSITION_DUR) {
        const u = easeInOutCubic((time - transStart) / TRANSITION_DUR);
        dx = transFromDx + (st.dx - transFromDx) * u;
        scaleDy = transFromDy + (st.scaleDy + idleBreath - transFromDy) * u;
      } else if (time < transStart) {
        transActive = false;
      } else {
        transActive = false;
      }

      currentDx = dx;
      currentScaleDy = scaleDy;
      currentAvgText = st.avgShown;

      const lagFloat = dx / PITCH;
      const nearLag = Math.round(lagFloat);
      const lockFrac = clamp(1 - Math.abs(lagFloat - nearLag) / 0.16, 0, 1);

      // 1. Move carriage and roll flanged wheels (exact pure rolling: deg = dx / r * 180/PI)
      setAttr(dom.carriage, 'transform', `translate(${dx.toFixed(2)} 0)`);
      const wheelDeg = ((dx / WHEEL_R) * (180 / Math.PI)).toFixed(1);
      for (let i = 0; i < dom.wheels.length; i++) {
        const w = WHEEL_CENTERS[i];
        setAttr(dom.wheels[i], 'transform', `translate(${w.x} ${w.y}) rotate(${wheelDeg})`);
      }

      // Highlight carriage detent tab and rail socket when locked at integer lag
      const locked = st.lockedLag >= 0 && lockFrac > 0.72 ? st.lockedLag : -1;
      setAttr(dom.detentTab, 'fill', locked >= 0 ? 'var(--sk-blue-band)' : 'var(--sk-blue-mid)');
      for (let lag = 0; lag < dom.detents.length; lag++) {
        setAttr(dom.detents[lag], 'fill', lag === locked ? 'var(--sk-blue-mid)' : 'var(--sk-card)');
      }

      // Gentle datum line flow
      setAttr(dom.upperZero, 'stroke-dashoffset', dashOffset);
      setAttr(dom.lowerZero, 'stroke-dashoffset', dashOffset);

      // 2. Column alignment guides & unpaired empty press slots
      const unpairedPulse = 0.62 + 0.3 * Math.sin(time * 3.1);
      for (let col = 0; col < TOTAL_COLS; col++) {
        const hasUpper = col >= 0 && col < N;
        const lowIdx = col - nearLag;
        const hasLower = lowIdx >= 0 && lowIdx < N;
        const cg = dom.colGuides[col];
        const um = dom.unpairedMarks[col];

        if (hasUpper && hasLower) {
          const prod = SEQ[col] * SEQ[lowIdx];
          setAttr(cg.band, 'opacity', (0.78 * lockFrac).toFixed(2));
          setAttr(
            cg.band,
            'fill',
            st.showProducts && st.pressFrac > 0.1
              ? prod < 0
                ? 'var(--sk-accent-soft)'
                : 'var(--sk-pale-strong)'
              : 'var(--sk-pale)'
          );
          setAttr(
            cg.band,
            'stroke',
            st.showProducts && st.pressFrac > 0.1
              ? prod < 0
                ? 'var(--sk-accent)'
                : 'var(--sk-blue-mid)'
              : 'var(--sk-pale-border)'
          );
          setAttr(cg.line, 'opacity', (0.7 + 0.25 * lockFrac).toFixed(2));
          setAttr(cg.line, 'stroke', 'var(--sk-blue-line)');
          setAttr(um.g, 'opacity', 0);
        } else if (hasUpper || hasLower) {
          setAttr(cg.band, 'opacity', 0);
          setAttr(cg.line, 'opacity', (0.38 * lockFrac).toFixed(2));
          setAttr(cg.line, 'stroke', 'var(--sk-pale-border)');
          if (st.showProducts && lockFrac > 0.15) {
            setAttr(um.g, 'opacity', (unpairedPulse * lockFrac).toFixed(2));
            if (hasUpper) {
              setAttr(um.stem, 'y1', Math.max(UPPER_Y + 7, upperTipY(SEQ[col])).toFixed(1));
              setAttr(um.stem, 'y2', (LANE_FLOOR_Y - TILE_H + 2).toFixed(1));
            } else {
              setAttr(um.stem, 'y1', LANE_BOT_Y.toFixed(1));
              setAttr(um.stem, 'y2', Math.min(LOWER_Y - 7, lowerTipY(SEQ[lowIdx])).toFixed(1));
            }
          } else {
            setAttr(um.g, 'opacity', 0);
          }
        } else {
          setAttr(cg.band, 'opacity', 0);
          setAttr(cg.line, 'opacity', 0);
          setAttr(um.g, 'opacity', 0);
        }
      }

      // 3. Tooth highlights during active press
      for (let i = 0; i < N; i++) {
        const ft = dom.fixedTeeth[i];
        const stTooth = dom.shiftedTeeth[i];
        setAttr(ft.body, 'fill', ft.baseFill);
        setAttr(stTooth.body, 'fill', stTooth.baseFill);
      }
      if (st.showProducts && st.pressFrac > 0.15 && st.activePairs) {
        for (let k = 0; k < st.activePairs.length; k++) {
          const p = st.activePairs[k];
          const hiFill = p.product < 0 ? 'var(--sk-accent-soft)' : 'var(--sk-pale)';
          const uIdx = p.col;
          const lIdx = p.col - nearLag;
          if (uIdx >= 0 && uIdx < N) setAttr(dom.fixedTeeth[uIdx].body, 'fill', hiFill);
          if (lIdx >= 0 && lIdx < N) setAttr(dom.shiftedTeeth[lIdx].body, 'fill', hiFill);
        }
      }

      // 4. Press jaws (close down onto overlapping columns during press phase)
      const activeByCol = Object.create(null);
      if (st.activePairs) {
        for (let i = 0; i < st.activePairs.length; i++) {
          activeByCol[st.activePairs[i].col] = st.activePairs[i];
        }
      }
      for (let col = 0; col < N; col++) {
        const jaw = dom.pressJaws[col];
        const pair = st.showProducts ? activeByCol[col] : null;
        if (!pair) {
          setAttr(jaw.g, 'opacity', 0);
        } else {
          const isNeg = pair.product < 0;
          const jawColor = isNeg ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
          const ramShift = (st.pressFrac * 10).toFixed(2);
          setAttr(jaw.g, 'opacity', lockFrac > 0.25 ? lockFrac.toFixed(2) : 0);
          setAttr(jaw.ram, 'transform', `translate(0 ${ramShift})`);
          setAttr(jaw.ramPlate, 'fill', jawColor);
          setAttr(jaw.anvil, 'fill', jawColor);

          const uY1 = pair.upper === -1 ? upperTipY(-1) : UPPER_Y + 7;
          const lY2 = pair.lower === 1 ? lowerTipY(1) : LOWER_Y - 7;
          setAttr(jaw.upperLink, 'y1', uY1.toFixed(1));
          setAttr(jaw.upperLink, 'y2', (339 + st.pressFrac * 10).toFixed(1));
          setAttr(jaw.upperLink, 'stroke', jawColor);
          setAttr(jaw.upperLink, 'opacity', st.pressLinksOp.toFixed(2));
          setAttr(jaw.lowerLink, 'y2', lY2.toFixed(1));
          setAttr(jaw.lowerLink, 'stroke', jawColor);
          setAttr(jaw.lowerLink, 'opacity', st.pressLinksOp.toFixed(2));
        }
      }

      // 5. Rolling product tiles
      for (let i = 0; i < dom.rollingTiles.length; i++) {
        const tile = dom.rollingTiles[i];
        const spec = rollingTileSpecs[i];
        if (!spec || spec.opacity <= 0.01) {
          setAttr(tile.g, 'opacity', 0);
        } else {
          applyTileSign(tile, spec.val);
          setAttr(tile.g, 'opacity', spec.opacity.toFixed(2));
          const sx = spec.scaleY < 0.999 ? ` scale(1 ${spec.scaleY.toFixed(3)})` : '';
          const rot = Math.abs(spec.rotDeg) > 0.05 ? ` rotate(${spec.rotDeg.toFixed(1)})` : '';
          // Pivot around bottom-center (TILE_W/2, TILE_H)
          setAttr(
            tile.g,
            'transform',
            `translate(${spec.cx.toFixed(1)} ${spec.bottomY.toFixed(1)})${rot}${sx} translate(${-TILE_W / 2} ${-TILE_H})`
          );
        }
      }

      // 6. Chute rollers rotate smoothly as tiles roll across
      const rollerDeg = ((st.rollerTravel / ROLLER_R) * (180 / Math.PI)).toFixed(1);
      for (let i = 0; i < dom.rollers.length; i++) {
        const r = CHUTE_ROLLERS[i];
        setAttr(dom.rollers[i], 'transform', `translate(${r.x} ${r.y}) rotate(${rollerDeg})`);
      }

      // 7. Landed pan tiles (ride inside scale-assembly; fade cleanly if stepping back to Step 1)
      let fadingBack = false;
      let fadeBackOp = 0;
      if (exitTiles && !st.showProducts) {
        const et = time - exitTiles.startTime;
        if (et >= 0 && et < EXIT_FADE_DUR) {
          fadingBack = true;
          fadeBackOp = 1 - easeOutCubic(et / EXIT_FADE_DUR);
        } else if (et >= EXIT_FADE_DUR) {
          exitTiles = null;
        }
      }

      for (let i = 0; i < dom.panTiles.length; i++) {
        const tile = dom.panTiles[i];
        const spec = panTileSpecs[i];
        if (spec && spec.opacity > 0.01) {
          applyTileSign(tile, spec.val);
          setAttr(tile.g, 'opacity', spec.opacity.toFixed(2));
          setAttr(tile.g, 'transform', `translate(${spec.x.toFixed(1)} ${spec.y.toFixed(1)})`);
        } else if (fadingBack) {
          const lagData = LAG_DATA[clamp(exitTiles.lag, 0, MAX_LAG)];
          const slotLefts = getPanSlotLefts(lagData.count);
          if (i < lagData.count) {
            applyTileSign(tile, lagData.pairs[i].product);
            setAttr(tile.g, 'opacity', fadeBackOp.toFixed(2));
            setAttr(tile.g, 'transform', `translate(${slotLefts[i].toFixed(1)} ${(PAN_FLOOR_Y - TILE_H).toFixed(1)})`);
          } else {
            setAttr(tile.g, 'opacity', 0);
          }
        } else {
          setAttr(tile.g, 'opacity', 0);
        }
      }

      // 8. Balance scale pan, accordion spring, pointer, gauge pillar dots, and calculated result
      const clampedDy = clamp(scaleDy, -84, 84);
      setAttr(dom.scaleAssembly, 'transform', `translate(0 ${clampedDy.toFixed(2)})`);
      setAttr(dom.scaleSpring, 'd', buildSpringPath(clampedDy));

      const hasVal = st.avgVal !== null;
      const isNeg = hasVal && st.avgVal < -0.05;
      const isPos = hasVal && st.avgVal > 0.05;
      const isZero = hasVal && !isNeg && !isPos;

      setAttr(
        dom.pointerHead,
        'fill',
        isNeg ? 'var(--sk-accent)' : isPos ? 'var(--sk-blue-mid)' : 'var(--sk-blue-band)'
      );
      setAttr(dom.tickPlus1, 'fill', isPos ? 'var(--sk-blue-mid)' : 'var(--sk-card)');
      setAttr(dom.tickZero, 'fill', isZero || !hasVal ? 'var(--sk-blue-line)' : 'var(--sk-card)');
      setAttr(dom.tickMinus1, 'fill', isNeg ? 'var(--sk-accent)' : 'var(--sk-card)');

      if (dom.resultEl) {
        setText(dom.resultEl, st.avgShown);
        setAttr(
          dom.resultEl,
          'fill',
          isNeg ? 'var(--sk-accent)' : isPos ? 'var(--sk-blue-mid)' : 'var(--sk-navy)'
        );
      }
    },

    dispose() {
      dom = null;
      exitTiles = null;
      clearSpecs();
    },
  });
})();

Scene.register('shannon-definition', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#shannon-definition-' + id);

    // Exact shared data & geometry constants (match scene.svg.js)
    const NUM_BINS = 4;
    const TOTAL_TOKENS = 8;
    const EQUAL_COUNTS = [2, 2, 2, 2];
    const ONE_COUNTS = [8, 0, 0, 0];
    const EQUAL_TARGETS = [0, 1, 2, 3, 0, 1, 2, 3];
    const ONE_TARGETS = [0, 0, 0, 0, 0, 0, 0, 0];

    const PIVOT_X = 690;
    const PIVOT_Y = 798;
    const SCALE_X = 216;
    const LINE_END_X = 1142;
    const ZERO_Y = 772;
    const UNIT_PX = 32; // exact: 8 units x 32 px = 256 px (y 772 -> 516)
    const CUP_CX = [345, 575, 805, 1035];
    const CUP_RIM_Y = 486;

    const RAIL_START_X = 200;
    const RAIL_Y = 370;
    const V_RAIL = 640; // px/s
    const GRAVITY = 4800; // px/s^2
    const LAND_SETTLE = 0.16;

    const LANE_Y = 440;
    const BRANCH_X = 1176;
    const BRANCH_EQ_LEN = 38;
    const BRANCH_ONE_LEN = 76;
    const PROB_SPEED = 580; // px/s

    const MAX_TILT_DEG = 0.12; // Keeps the completed count within one pixel of the fixed scale.
    const MAX_TORQUE = TOTAL_TOKENS * Math.abs(CUP_CX[0] - PIVOT_X); // 8 * 345 = 2760

    const MINI_BOTTOM = 55;
    const MINI_UNIT_PX = 6; // 8 * 6 = 48 px (y 55 -> 7)

    // Mapping helpers: one for index->x, one for count->y
    function binToX(bin) {
      return CUP_CX[bin];
    }
    function countToY(count) {
      return ZERO_Y - count * UNIT_PX;
    }
    function slotCenterY(row) {
      return countToY(row + 0.5);
    }
    function miniBarY(count) {
      return MINI_BOTTOM - count * MINI_UNIT_PX;
    }
    function miniBarH(count) {
      return count * MINI_UNIT_PX;
    }

    // Exact entropy & fraction helpers (calculated from arrays, never hardcoded)
    function gcd(a, b) {
      let x = Math.abs(a);
      let y = Math.abs(b);
      while (y !== 0) {
        const t = y;
        y = x % y;
        x = t;
      }
      return x || 1;
    }
    function formatFraction(num, den) {
      if (num <= 0) return '0';
      if (num >= den) return '1';
      const g = gcd(num, den);
      return (num / g) + '/' + (den / g);
    }
    function calcEntropy(counts) {
      let total = 0;
      for (let i = 0; i < counts.length; i++) total += counts[i];
      if (total <= 0) return null;
      let h = 0;
      for (let i = 0; i < counts.length; i++) {
        if (counts[i] > 0) {
          const p = counts[i] / total;
          h -= p * Math.log2(p);
        }
      }
      return Math.abs(h) < 1e-12 ? 0 : h;
    }
    function formatBits(val) {
      if (val === null || !Number.isFinite(val)) return '–';
      if (Math.abs(val - Math.round(val)) < 1e-9) return String(Math.round(val));
      return val.toFixed(1);
    }

    const H_EQUAL = calcEntropy(EQUAL_COUNTS);
    const H_ONE = calcEntropy(ONE_COUNTS);
    const H_EQUAL_STR = formatBits(H_EQUAL);
    const H_ONE_STR = formatBits(H_ONE);

    // Precompute torque-to-angle mapping helper
    function torqueFromCounts(counts) {
      let tau = 0;
      for (let i = 0; i < NUM_BINS; i++) {
        tau += counts[i] * (CUP_CX[i] - PIVOT_X);
      }
      return tau;
    }
    function angleFromTorque(tau) {
      const a = (tau / MAX_TORQUE) * MAX_TILT_DEG;
      return Math.max(-MAX_TILT_DEG, Math.min(MAX_TILT_DEG, a));
    }
    function shelfToWorld(lx, ly, angleDeg) {
      const rad = (angleDeg * Math.PI) / 180;
      const c = Math.cos(rad);
      const s = Math.sin(rad);
      const dx = lx - PIVOT_X;
      const dy = ly - PIVOT_Y;
      return {
        x: PIVOT_X + dx * c - dy * s,
        y: PIVOT_Y + dx * s + dy * c,
      };
    }

    // Smooth easing & Bezier helpers
    function clamp01(v) {
      return v < 0 ? 0 : v > 1 ? 1 : v;
    }
    function easeOutCubic(v) {
      const t = clamp01(v);
      const inv = 1 - t;
      return 1 - inv * inv * inv;
    }
    function easeInOutCubic(v) {
      const t = clamp01(v);
      return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
    }
    function cubicBezier(p0, p1, p2, p3, s) {
      const inv = 1 - s;
      return inv * inv * inv * p0 +
        3 * inv * inv * s * p1 +
        3 * inv * s * s * p2 +
        s * s * s * p3;
    }

    // Build SVG element helper
    function makeEl(tag, attrs, parent) {
      const el = document.createElementNS(NS, tag);
      if (attrs) {
        const keys = Object.keys(attrs);
        for (let i = 0; i < keys.length; i++) {
          el.setAttribute(keys[i], String(attrs[keys[i]]));
        }
      }
      if (parent) parent.appendChild(el);
      return el;
    }

    // Cache DOM refs
    const gridGroup = q('grid');
    const ticksGroup = q('ticks');
    const shelfGroup = q('shelf-group');
    const hopperWheel = q('hopper-wheel');
    const cupTokensGroup = q('cup-tokens');
    const rollingTokensGroup = q('rolling-tokens');
    const probTokensGroup = q('prob-tokens');
    const branchEqual = q('branch-equal');
    const branchOne = q('branch-one');
    const branchNode = q('branch-node');
    const resultEqualGroup = q('result-equal');
    const resultOneGroup = q('result-one');
    const miniEqualBarsGroup = q('mini-equal-bars');
    const miniOneBarsGroup = q('mini-one-bars');
    const resEqualText = q('res-equal');
    const resOneText = q('res-one');

    const gates = [];
    for (let i = 0; i < NUM_BINS; i++) {
      const g = q('gate-' + i);
      gates.push({
        group: g,
        rect: g ? g.querySelector('rect') : null,
      });
    }

    const miniEqualBars = miniEqualBarsGroup
      ? Array.prototype.slice.call(miniEqualBarsGroup.querySelectorAll('rect'))
      : [];
    const miniOneBars = miniOneBarsGroup
      ? Array.prototype.slice.call(miniOneBarsGroup.querySelectorAll('rect'))
      : [];

    // Clear dynamic groups cleanly (safe if setup is called again)
    [gridGroup, ticksGroup, cupTokensGroup, rollingTokensGroup, probTokensGroup].forEach((g) => {
      if (g) {
        while (g.firstChild) g.removeChild(g.firstChild);
      }
    });

    // 1. Build horizontal gridlines at levels 2, 4, 6, 8
    const GRID_LEVELS = [2, 4, 6, 8];
    if (gridGroup) {
      for (let i = 0; i < GRID_LEVELS.length; i++) {
        const y = countToY(GRID_LEVELS[i]);
        makeEl('line', {
          x1: SCALE_X,
          y1: y,
          x2: LINE_END_X,
          y2: y,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 2,
          'stroke-dasharray': '8 8',
          'stroke-linecap': 'round',
        }, gridGroup);
      }
    }

    // 2. Build scale ticks & labels (0, 2, 4, 6, 8)
    const TICK_LEVELS = [0, 2, 4, 6, 8];
    if (ticksGroup) {
      for (let i = 0; i < TICK_LEVELS.length; i++) {
        const val = TICK_LEVELS[i];
        const y = countToY(val);
        makeEl('line', {
          x1: SCALE_X - 12,
          y1: y,
          x2: SCALE_X,
          y2: y,
          stroke: 'var(--sk-navy)',
          'stroke-width': 3.5,
          'stroke-linecap': 'round',
        }, ticksGroup);
        const label = makeEl('text', {
          x: SCALE_X - 20,
          y: y + 14,
          'text-anchor': 'end',
          'font-family': 'inherit',
          'font-size': 45,
          'font-weight': 650,
          fill: 'var(--sk-navy)',
        }, ticksGroup);
        label.textContent = String(val);
      }
    }

    // 3. Build 8 seated token slabs (inside shelf-group so they tilt with the cups)
    // Exact outer slab height = 32 px (29.5 + 2.5 stroke) -> stack matches scale lines exactly
    const cupTokens = [];
    if (cupTokensGroup) {
      for (let i = 0; i < TOTAL_TOKENS; i++) {
        const g = makeEl('g', { opacity: 0 }, cupTokensGroup);
        const body = makeEl('rect', {
          x: -60,
          y: -16,
          width: 120,
          height: 30.75,
          rx: 6,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }, g);
        // Flat textbook inner machined weight details
        makeEl('rect', {
          x: -48,
          y: -3.5,
          width: 16,
          height: 7,
          rx: 2,
          fill: 'var(--sk-pale-strong)',
        }, g);
        makeEl('rect', {
          x: 32,
          y: -3.5,
          width: 16,
          height: 7,
          rx: 2,
          fill: 'var(--sk-pale-strong)',
        }, g);
        makeEl('line', {
          x1: -22,
          y1: 0,
          x2: 22,
          y2: 0,
          stroke: 'var(--sk-card)',
          'stroke-width': 2.5,
          'stroke-linecap': 'round',
        }, g);
        cupTokens.push({ group: g, body });
      }
    }

    // 4. Build 8 rolling puck tokens (outside shelf-group for rail travel & drops)
    const rollingTokens = [];
    if (rollingTokensGroup) {
      for (let i = 0; i < TOTAL_TOKENS; i++) {
        const g = makeEl('g', { opacity: 0 }, rollingTokensGroup);
        const circle = makeEl('circle', {
          cx: 0,
          cy: 0,
          r: 12,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }, g);
        // Spoke line & hub so rolling rotation is clearly visible
        makeEl('line', {
          x1: -7.5,
          y1: 0,
          x2: 7.5,
          y2: 0,
          stroke: 'var(--sk-card)',
          'stroke-width': 2.5,
          'stroke-linecap': 'round',
        }, g);
        makeEl('line', {
          x1: 0,
          y1: -7.5,
          x2: 0,
          y2: 7.5,
          stroke: 'var(--sk-card)',
          'stroke-width': 2.5,
          'stroke-linecap': 'round',
        }, g);
        makeEl('circle', {
          cx: 0,
          cy: 0,
          r: 3,
          fill: 'var(--sk-navy)',
        }, g);
        rollingTokens.push({ group: g, circle });
      }
    }

    // 5. Build 4 probability fraction badges + 3 subtle hold-state flow beads
    const probBadges = [];
    if (probTokensGroup) {
      for (let i = 0; i < NUM_BINS; i++) {
        const g = makeEl('g', { opacity: 0 }, probTokensGroup);
        const rect = makeEl('rect', {
          x: -41,
          y: -22,
          width: 82,
          height: 44,
          rx: 10,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 3,
        }, g);
        const txt = makeEl('text', {
          x: 0,
          y: 14,
          'text-anchor': 'middle',
          'font-family': 'inherit',
          'font-size': 45,
          'font-weight': 650,
          fill: 'var(--sk-navy)',
        }, g);
        txt.textContent = '0';
        probBadges.push({ group: g, rect, txt });
      }
    }
    const flowBeads = [];
    if (probTokensGroup) {
      for (let i = 0; i < 3; i++) {
        const bead = makeEl('circle', {
          cx: CUP_CX[0],
          cy: LANE_Y,
          r: 5,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-card)',
          'stroke-width': 2,
          opacity: 0,
        }, probTokensGroup);
        flowBeads.push(bead);
      }
    }

    // Precompute deterministic rail-routing schedules
    function buildRailSchedule(targets, spacing) {
      const items = [];
      const rowCounter = [0, 0, 0, 0];
      for (let i = 0; i < TOTAL_TOKENS; i++) {
        const bin = targets[i];
        const row = rowCounter[bin];
        rowCounter[bin] = row + 1;
        const launch = i * spacing;
        const arriveX = CUP_CX[bin];
        const travelDur = (arriveX - RAIL_START_X) / V_RAIL;
        const arrive = launch + travelDur;
        const landLocalY = slotCenterY(row);
        const dropDist = landLocalY - RAIL_Y;
        const dropDur = Math.sqrt((2 * dropDist) / GRAVITY);
        const land = arrive + dropDur;
        items.push({
          id: i,
          bin,
          row,
          launch,
          arrive,
          arriveX,
          travelDur,
          dropDur,
          land,
          landLocalY,
        });
      }
      return items;
    }

    const EQUAL_SCHED = buildRailSchedule(EQUAL_TARGETS, 0.32); // last lands ~3.91, settles ~4.07
    const ONE_SCHED = buildRailSchedule(ONE_TARGETS, 0.30);     // last lands ~2.55, settles ~2.71

    // Precompute deterministic tip-and-pour schedule (Step 2 pass 0: [2,2,2,2] -> [8,0,0,0])
    const TIP_SPEED = 750; // px/s rolling downhill across cup rims
    const TIP_BASE_TOKENS = [
      { id: 0, bin: 0, row: 0 },
      { id: 4, bin: 0, row: 1 },
    ];
    const TIP_MOVERS = [
      { id: 5, srcBin: 1, srcRow: 1, dstRow: 2, start: 0.45 },
      { id: 1, srcBin: 1, srcRow: 0, dstRow: 3, start: 0.80 },
      { id: 6, srcBin: 2, srcRow: 1, dstRow: 4, start: 0.95 },
      { id: 2, srcBin: 2, srcRow: 0, dstRow: 5, start: 1.30 },
      { id: 7, srcBin: 3, srcRow: 1, dstRow: 6, start: 1.45 },
      { id: 3, srcBin: 3, srcRow: 0, dstRow: 7, start: 1.80 },
    ].map((m) => {
      const liftDur = 0.20;
      const rollStart = m.start + liftDur;
      const srcX = CUP_CX[m.srcBin];
      const dstX = CUP_CX[0];
      const rollDur = (srcX - dstX) / TIP_SPEED;
      const dropStart = rollStart + rollDur;
      const dropDist = slotCenterY(m.dstRow) - (CUP_RIM_Y - 12);
      const dropDur = Math.sqrt((2 * dropDist) / GRAVITY);
      const land = dropStart + dropDur;
      return {
        id: m.id,
        srcBin: m.srcBin,
        srcRow: m.srcRow,
        dstRow: m.dstRow,
        srcX,
        dstX,
        start: m.start,
        liftDur,
        rollStart,
        rollDur,
        dropStart,
        dropDur,
        land,
      };
    });

    // Helper: dirty-checked attribute & text setters
    const cache = new WeakMap();
    function setAttr(el, name, val) {
      if (!el) return;
      const s = String(val);
      let m = cache.get(el);
      if (!m) {
        m = Object.create(null);
        cache.set(el, m);
      }
      if (m[name] !== s) {
        m[name] = s;
        el.setAttribute(name, s);
      }
    }
    function setText(el, val) {
      if (!el) return;
      const s = String(val);
      let m = cache.get(el);
      if (!m) {
        m = Object.create(null);
        cache.set(el, m);
      }
      if (m.__text !== s) {
        m.__text = s;
        el.textContent = s;
      }
    }

    // Pure wheel rotation helper (continuous monotonic speed, never reverses or jumps)
    function wheelAngle(tAbs, active) {
      const base = tAbs * 28;
      if (!active) return base;
      return base;
    }

    // Store frame-independent state
    this._s = {
      step: 1,
      stepStart: 0,
      lastT: 0,
      // Cached DOM refs & constants
      shelfGroup,
      hopperWheel,
      gates,
      cupTokens,
      rollingTokens,
      probBadges,
      flowBeads,
      branchEqual,
      branchOne,
      branchNode,
      resultEqualGroup,
      resultOneGroup,
      miniEqualBars,
      miniOneBars,
      resEqualText,
      resOneText,
      // Schedules & helpers
      EQUAL_SCHED,
      ONE_SCHED,
      TIP_BASE_TOKENS,
      TIP_MOVERS,
      EQUAL_COUNTS,
      ONE_COUNTS,
      H_EQUAL_STR,
      H_ONE_STR,
      NUM_BINS,
      TOTAL_TOKENS,
      CUP_CX,
      CUP_RIM_Y,
      RAIL_START_X,
      RAIL_Y,
      V_RAIL,
      GRAVITY,
      LAND_SETTLE,
      LANE_Y,
      BRANCH_X,
      BRANCH_EQ_LEN,
      BRANCH_ONE_LEN,
      PROB_SPEED,
      MAX_TILT_DEG,
      PIVOT_X,
      PIVOT_Y,
      slotCenterY,
      miniBarY,
      miniBarH,
      formatFraction,
      torqueFromCounts,
      angleFromTorque,
      shelfToWorld,
      clamp01,
      easeOutCubic,
      easeInOutCubic,
      cubicBezier,
      setAttr,
      setText,
      // Internal smooth wheel phase counter (purely driven from t/dt with clamp on jump)
      wheelDeg: 0,
      wheelLastT: null,
    };

    // Initial pre-step reset to ensure clean starting state
    this._s.setText(resEqualText, '–');
    this._s.setText(resOneText, '–');
    for (let i = 0; i < miniEqualBars.length; i++) {
      this._s.setAttr(miniEqualBars[i], 'y', miniBarY(0));
      this._s.setAttr(miniEqualBars[i], 'height', miniBarH(0));
    }
    for (let i = 0; i < miniOneBars.length; i++) {
      this._s.setAttr(miniOneBars[i], 'y', miniBarY(0));
      this._s.setAttr(miniOneBars[i], 'height', miniBarH(0));
    }
  },

  step(n, api) {
    const s = this._s;
    if (!s) return;
    const clamped = Math.max(1, Math.min(3, n | 0));
    s.step = clamped;
    s.stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : s.lastT;
    // Reset wheel jump detector only if jumping backward
    s.wheelLastT = null;
  },

  draw(api, t, dt) {
    const s = this._s;
    if (!s) return;
    s.lastT = t;

    const step = s.step;
    const stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : s.stepStart;
    const localT = Math.max(0, t - stepStart);

    // Clear all visual slots prior to computing this frame
    const {
      CUP_CX, CUP_RIM_Y, RAIL_START_X, RAIL_Y, V_RAIL, GRAVITY, LAND_SETTLE,
      LANE_Y, BRANCH_X, BRANCH_EQ_LEN, BRANCH_ONE_LEN, PROB_SPEED,
      PIVOT_X, PIVOT_Y, NUM_BINS, TOTAL_TOKENS,
      setAttr, setText, clamp01, easeOutCubic, easeInOutCubic, cubicBezier,
      slotCenterY, miniBarY, miniBarH, formatFraction, torqueFromCounts,
      angleFromTorque, shelfToWorld,
    } = s;

    // Decide current scenario mode & phase timing
    // mode: 'equal-rail' | 'one-tip' | 'one-rail'
    let mode = 'equal-rail';
    let u = 0;
    let cycleLen = 9.0;
    let riseStart = 4.08;
    let travelStart = 4.38;
    let holdStart = 5.88;
    let clearStart = 8.55;

    let showEqualResult = false;
    let showOneResult = false;
    let rowEqualOpacity = 1;
    let rowOneOpacity = 0.28;
    let miniEqualStatic = false;
    let miniOneStatic = false;

    if (step === 1) {
      const cycle = 9.0;
      const pass = Math.floor(localT / cycle);
      u = localT - pass * cycle;
      mode = 'equal-rail';
      cycleLen = cycle;
      riseStart = 4.08;
      travelStart = 4.38;
      holdStart = 5.88;
      clearStart = 8.55;
      showEqualResult = pass >= 1 || u >= holdStart;
      showOneResult = false;
      rowEqualOpacity = 1;
      rowOneOpacity = 0.28;
    } else if (step === 2) {
      showEqualResult = true;
      miniEqualStatic = true;
      rowEqualOpacity = 1;
      rowOneOpacity = 1;
      const pass0Len = 8.80;
      if (localT < pass0Len) {
        mode = 'one-tip';
        u = localT;
        cycleLen = pass0Len;
        riseStart = 3.15;
        travelStart = 3.45;
        holdStart = 5.01;
        clearStart = 8.35;
        showOneResult = u >= holdStart;
      } else {
        const repLen = 8.60;
        const repT = localT - pass0Len;
        const repPass = Math.floor(repT / repLen);
        u = repT - repPass * repLen;
        mode = 'one-rail';
        cycleLen = repLen;
        riseStart = 2.75;
        travelStart = 3.05;
        holdStart = 4.61;
        clearStart = 8.15;
        showOneResult = true;
      }
    } else {
      // Step 3: alternate Equal rail routing (9s) and One-bin rail routing (9s)
      showEqualResult = true;
      showOneResult = true;
      rowEqualOpacity = 1;
      rowOneOpacity = 1;
      const half = 9.0;
      const sub = localT % (half * 2);
      if (sub < half) {
        mode = 'equal-rail';
        u = sub;
        cycleLen = half;
        riseStart = 4.08;
        travelStart = 4.38;
        holdStart = 5.88;
        clearStart = 8.55;
        miniOneStatic = true;
      } else {
        mode = 'one-rail';
        u = sub - half;
        cycleLen = half;
        riseStart = 2.75;
        travelStart = 3.05;
        holdStart = 4.61;
        clearStart = 8.55;
        miniEqualStatic = true;
      }
    }

    const isClear = u >= clearStart;
    const clearProg = isClear ? easeInOutCubic((u - clearStart) / (cycleLen - clearStart)) : 0;

    // ------------------------------------------------------------------
    // 1. Compute cup counts, shelf tilt, token poses, gate angles
    // ------------------------------------------------------------------
    const curCounts = [0, 0, 0, 0];
    const gateDegs = [0, 0, 0, 0];
    const gateAccent = [false, false, false, false];
    let hopperActive = false;

    // Default hidden state for tokens
    const cupVis = new Array(TOTAL_TOKENS);
    const rollVis = new Array(TOTAL_TOKENS);
    for (let i = 0; i < TOTAL_TOKENS; i++) {
      cupVis[i] = null;
      rollVis[i] = null;
    }

    let shelfTargetAngle = 0;
    let shelfWobble = 0;
    let activeTokenId = -1;

    if (mode === 'equal-rail' || mode === 'one-rail') {
      const sched = mode === 'equal-rail' ? s.EQUAL_SCHED : s.ONE_SCHED;
      const lastDispatch = sched[sched.length - 1].launch + 0.25;
      hopperActive = u >= 0 && u < lastDispatch;

      // Determine latest in-flight token for single-focus orange highlight
      for (let i = sched.length - 1; i >= 0; i--) {
        if (u >= sched[i].launch && u < sched[i].land + 0.14) {
          activeTokenId = sched[i].id;
          break;
        }
      }

      // Open gates for active arrivals
      if (mode === 'one-rail') {
        // Gate 0 stays smoothly open while all 8 tokens funnel into Bin 1
        const openStart = 0.06;
        const closeStart = sched[sched.length - 1].arrive + 0.18;
        if (u >= openStart && u < closeStart) {
          const openP = easeOutCubic((u - openStart) / 0.16);
          gateDegs[0] = -50 * openP;
          gateAccent[0] = true;
        } else if (u >= closeStart && u < closeStart + 0.24) {
          const closeP = easeInOutCubic((u - closeStart) / 0.24);
          gateDegs[0] = -50 * (1 - closeP);
        }
      } else {
        for (let i = 0; i < sched.length; i++) {
          const it = sched[i];
          const gOpen = it.arrive - 0.08;
          const gClose = it.arrive + 0.14;
          if (u >= gOpen && u <= gClose) {
            let k = 1;
            if (u < gOpen + 0.06) k = easeOutCubic((u - gOpen) / 0.06);
            else if (u > gClose - 0.07) k = 1 - easeInOutCubic((u - (gClose - 0.07)) / 0.07);
            const ang = -50 * k;
            if (ang < gateDegs[it.bin]) {
              gateDegs[it.bin] = ang;
              gateAccent[it.bin] = k > 0.2;
            }
          }
        }
      }

      // First pass: accumulate landed counts & torque impulses so shelf angle is exact
      for (let i = 0; i < sched.length; i++) {
        const it = sched[i];
        if (u >= it.land) {
          curCounts[it.bin]++;
          const age = u - it.land;
          if (age < 0.75) {
            const lever = (CUP_CX[it.bin] - PIVOT_X) / 345; // -1..+1
            shelfWobble += lever * 0.42 * Math.exp(-6.5 * age) * Math.sin(17 * age);
          }
        }
      }
      // Smooth continuous torque shift so shelf never snaps when a token lands
      let smoothTorque = 0;
      for (let i = 0; i < sched.length; i++) {
        const it = sched[i];
        if (u >= it.land - 0.04) {
          const blend = easeOutCubic((u - (it.land - 0.04)) / 0.28);
          smoothTorque += blend * (CUP_CX[it.bin] - PIVOT_X);
        }
      }
      shelfTargetAngle = angleFromTorque(smoothTorque);
      if (isClear) {
        shelfTargetAngle *= (1 - clearProg);
        shelfWobble *= (1 - clearProg);
      }

      const shelfAngleNow = shelfTargetAngle + 0.12 * shelfWobble + 0.018 * Math.sin(t * 1.9);

      // Second pass: compute exact world/local transforms for every token
      for (let i = 0; i < sched.length; i++) {
        const it = sched[i];
        const isAccent = it.id === activeTokenId && !isClear;

        if (u < it.launch) {
          continue;
        } else if (u < it.arrive) {
          // Rolling smoothly along overhead rail with no-slip rotation
          const rx = RAIL_START_X + (u - it.launch) * V_RAIL;
          const rotDeg = ((rx - RAIL_START_X) / 12) * (180 / Math.PI);
          rollVis[it.id] = { x: rx, y: RAIL_Y, scale: 1, rot: rotDeg, opacity: 1, accent: isAccent };
        } else if (u < it.land) {
          // Freefall under exact gravity into tilted slot world position
          const tau = u - it.arrive;
          const frac = tau / it.dropDur;
          const worldTarget = shelfToWorld(CUP_CX[it.bin], it.landLocalY, shelfAngleNow);
          const x = CUP_CX[it.bin] + (worldTarget.x - CUP_CX[it.bin]) * frac;
          const yStart = RAIL_Y;
          const yLin = yStart + (worldTarget.y - yStart) * frac * frac;
          // Blend gravity parabola cleanly to exact tilted target y
          const yGrav = yStart + 0.5 * GRAVITY * tau * tau;
          const y = yGrav + (worldTarget.y - (yStart + 0.5 * GRAVITY * it.dropDur * it.dropDur)) * frac * frac;
          const rotDeg = ((it.arriveX - RAIL_START_X) / 12) * (180 / Math.PI) + tau * 140;
          rollVis[it.id] = { x, y: Math.min(y, Math.max(yLin, worldTarget.y)), scale: 1, rot: rotDeg, opacity: 1, accent: isAccent };
        } else {
          // Seated inside tilted cup shelf (morphs from puck to 1-unit exact slab on landing)
          const age = u - it.land;
          let sx = 1;
          let sy = 1;
          let dy = 0;
          if (age < LAND_SETTLE) {
            const p = age / LAND_SETTLE;
            const e = easeOutCubic(p);
            const bounce = Math.sin(p * Math.PI) * 0.08;
            sx = 0.24 + (1 - 0.24) * e + bounce * 0.4;
            sy = 0.80 + (1 - 0.80) * e - bounce;
          }
          let op = 1;
          if (isClear) {
            op = 1 - clearProg;
            dy = 18 * clearProg;
            sx *= (1 - 0.12 * clearProg);
          }
          cupVis[it.id] = {
            x: CUP_CX[it.bin],
            y: it.landLocalY + dy,
            sx,
            sy,
            opacity: op,
            accent: isAccent,
          };
        }
      }
      // Save final shelf angle for rendering
      setAttr(s.shelfGroup, 'transform', 'rotate(' + shelfAngleNow.toFixed(3) + ' ' + PIVOT_X + ' ' + PIVOT_Y + ')');
    } else {
      // mode === 'one-tip' (Step 2 pass 0: [2,2,2,2] tips & rolls smoothly into Bin 1 -> [8,0,0,0])
      const movers = s.TIP_MOVERS;
      const baseTokens = s.TIP_BASE_TOKENS;

      // Compute smooth torque continuously as tokens leave Bins 1..3 and land in Bin 0
      let smoothTorque = torqueFromCounts(s.EQUAL_COUNTS);
      for (let i = 0; i < movers.length; i++) {
        const m = movers[i];
        if (u >= m.start) {
          const pOut = easeInOutCubic((u - m.start) / (m.rollStart - m.start));
          smoothTorque -= pOut * (CUP_CX[m.srcBin] - PIVOT_X);
        }
        if (u >= m.rollStart) {
          const pRoll = easeInOutCubic((u - m.rollStart) / (m.land - m.rollStart));
          smoothTorque += pRoll * (CUP_CX[0] - PIVOT_X);
        }
        if (u >= m.land) {
          const age = u - m.land;
          if (age < 0.70) {
            shelfWobble -= 0.36 * Math.exp(-6.5 * age) * Math.sin(17 * age);
          }
        }
      }
      shelfTargetAngle = angleFromTorque(smoothTorque);
      if (isClear) {
        shelfTargetAngle *= (1 - clearProg);
        shelfWobble *= (1 - clearProg);
      }
      const shelfAngleNow = shelfTargetAngle + 0.12 * shelfWobble + 0.018 * Math.sin(t * 1.9);

      // Base tokens already seated in Bin 0 (Rows 0 and 1)
      for (let i = 0; i < baseTokens.length; i++) {
        const b = baseTokens[i];
        let op = 1;
        let dy = 0;
        if (isClear) {
          op = 1 - clearProg;
          dy = 18 * clearProg;
        }
        cupVis[b.id] = {
          x: CUP_CX[b.bin],
          y: slotCenterY(b.row) + dy,
          sx: isClear ? 1 - 0.12 * clearProg : 1,
          sy: 1,
          opacity: op,
          accent: false,
        };
      }

      // Highlight latest active pouring token in orange
      for (let i = movers.length - 1; i >= 0; i--) {
        if (u >= movers[i].start && u < movers[i].land + 0.12) {
          activeTokenId = movers[i].id;
          break;
        }
      }

      // Animate the 6 pouring/rolling tokens from Bins 2..4 into Bin 1
      for (let i = 0; i < movers.length; i++) {
        const m = movers[i];
        const isAccent = m.id === activeTokenId && !isClear;

        if (u < m.start) {
          // Still sitting in original cup
          cupVis[m.id] = {
            x: CUP_CX[m.srcBin],
            y: slotCenterY(m.srcRow),
            sx: 1,
            sy: 1,
            opacity: 1,
            accent: false,
          };
        } else if (u < m.rollStart) {
          // Shrink horizontally and lift cleanly up to the cup rim inside its cup
          const p = easeOutCubic((u - m.start) / m.liftDur);
          const yStart = slotCenterY(m.srcRow);
          const yRim = CUP_RIM_Y - 12;
          cupVis[m.id] = {
            x: CUP_CX[m.srcBin],
            y: yStart + (yRim - yStart) * p,
            sx: 1 - 0.79 * p,
            sy: 1 - 0.28 * p,
            opacity: 1,
            accent: isAccent,
          };
        } else if (u < m.dropStart) {
          // Roll downhill left along the tilted rim plane (stays strictly below y=440 conduit!)
          const p = (u - m.rollStart) / m.rollDur;
          const lx = m.srcX + (m.dstX - m.srcX) * p;
          const worldPt = shelfToWorld(lx, CUP_RIM_Y - 12, shelfAngleNow);
          // Clamp top slightly below probability conduit line y=440 (r*scale ~ 10.2 -> cy >= 467)
          const cy = Math.max(467.5, worldPt.y);
          const rotDeg = ((lx - m.srcX) / 10.2) * (180 / Math.PI);
          rollVis[m.id] = { x: worldPt.x, y: cy, scale: 0.85, rot: rotDeg, opacity: 1, accent: isAccent };
        } else if (u < m.land) {
          // Drop cleanly down into Bin 1 tilted seat
          const tau = u - m.dropStart;
          const frac = tau / m.dropDur;
          const topPt = shelfToWorld(m.dstX, CUP_RIM_Y - 12, shelfAngleNow);
          const yStart = Math.max(467.5, topPt.y);
          const targetPt = shelfToWorld(m.dstX, slotCenterY(m.dstRow), shelfAngleNow);
          const x = topPt.x + (targetPt.x - topPt.x) * frac;
          const yGrav = yStart + 0.5 * GRAVITY * tau * tau;
          const y = yGrav + (targetPt.y - (yStart + 0.5 * GRAVITY * m.dropDur * m.dropDur)) * frac * frac;
          const rotDeg = ((m.dstX - m.srcX) / 10.2) * (180 / Math.PI) - tau * 140;
          rollVis[m.id] = { x, y, scale: 0.85, rot: rotDeg, opacity: 1, accent: isAccent };
        } else {
          // Settled into Bin 1!
          const age = u - m.land;
          let sx = 1;
          let sy = 1;
          let dy = 0;
          if (age < LAND_SETTLE) {
            const p = age / LAND_SETTLE;
            const e = easeOutCubic(p);
            const bounce = Math.sin(p * Math.PI) * 0.08;
            sx = 0.24 + (1 - 0.24) * e + bounce * 0.4;
            sy = 0.80 + (1 - 0.80) * e - bounce;
          }
          let op = 1;
          if (isClear) {
            op = 1 - clearProg;
            dy = 18 * clearProg;
            sx *= (1 - 0.12 * clearProg);
          }
          cupVis[m.id] = {
            x: CUP_CX[0],
            y: slotCenterY(m.dstRow) + dy,
            sx,
            sy,
            opacity: op,
            accent: isAccent,
          };
        }
      }

      setAttr(s.shelfGroup, 'transform', 'rotate(' + shelfAngleNow.toFixed(3) + ' ' + PIVOT_X + ' ' + PIVOT_Y + ')');
    }

    // Apply cup token visuals
    for (let i = 0; i < TOTAL_TOKENS; i++) {
      const ct = s.cupTokens[i];
      const v = cupVis[i];
      if (!v || v.opacity <= 0.005) {
        setAttr(ct.group, 'opacity', '0');
      } else {
        setAttr(ct.group, 'opacity', v.opacity.toFixed(3));
        setAttr(ct.group, 'transform',
          'translate(' + v.x.toFixed(1) + ' ' + v.y.toFixed(1) + ') scale(' + v.sx.toFixed(3) + ' ' + v.sy.toFixed(3) + ')');
        setAttr(ct.body, 'fill', v.accent ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      }
    }

    // Apply rolling puck visuals
    for (let i = 0; i < TOTAL_TOKENS; i++) {
      const rt = s.rollingTokens[i];
      const v = rollVis[i];
      if (!v || v.opacity <= 0.005) {
        setAttr(rt.group, 'opacity', '0');
      } else {
        setAttr(rt.group, 'opacity', v.opacity.toFixed(3));
        setAttr(rt.group, 'transform',
          'translate(' + v.x.toFixed(1) + ' ' + v.y.toFixed(1) + ') scale(' + v.scale.toFixed(3) + ') rotate(' + v.rot.toFixed(1) + ')');
        setAttr(rt.circle, 'fill', v.accent ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      }
    }

    // Apply gate rotations & active orange highlight
    for (let i = 0; i < NUM_BINS; i++) {
      const gx = CUP_CX[i] - 20; // 325, 555, 785, 1015
      setAttr(s.gates[i].group, 'transform', 'translate(' + gx + ' 424) rotate(' + gateDegs[i].toFixed(1) + ' 4 0)');
      setAttr(s.gates[i].rect, 'fill', gateAccent[i] ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    }

    // Spin hopper wheel continuously (faster when feeding tokens, gentle idle rotation during holds)
    if (s.wheelLastT === null || t < s.wheelLastT || t - s.wheelLastT > 0.5) {
      s.wheelDeg = (t * 95) % 36000;
    } else {
      const stepDt = Math.max(0, Math.min(0.1, dt || (t - s.wheelLastT)));
      s.wheelDeg += stepDt * (hopperActive ? 290 : 32);
    }
    s.wheelLastT = t;
    setAttr(s.hopperWheel, 'transform', 'translate(151 410) rotate(' + (s.wheelDeg % 360).toFixed(1) + ')');

    // ------------------------------------------------------------------
    // 2. Probability fraction badges rising & traveling along y=440
    // ------------------------------------------------------------------
    const isEqualMode = mode === 'equal-rail';
    const counts = isEqualMode ? s.EQUAL_COUNTS : s.ONE_COUNTS;
    const branchLen = isEqualMode ? BRANCH_EQ_LEN : BRANCH_ONE_LEN;

    // Equal mini-bars & One-bin mini-bar arrival progress
    const eqFillProg = [0, 0, 0, 0];
    let oneFillProg = 0;

    let anyBadgeTraveling = false;
    let eqBranchHot = false;
    let oneBranchHot = false;

    for (let i = 0; i < NUM_BINS; i++) {
      const badge = s.probBadges[i];
      const fracStr = formatFraction(counts[i], TOTAL_TOKENS);
      const isZero = counts[i] === 0;
      const plateW = isZero || counts[i] === TOTAL_TOKENS ? 52 : 82;

      const distToNode = BRANCH_X - CUP_CX[i];
      const totalDist = distToNode + branchLen;
      const arriveTime = travelStart + totalDist / PROB_SPEED;

      if (u < riseStart || u >= arriveTime + 0.08) {
        setAttr(badge.group, 'opacity', '0');
        if (u >= arriveTime) {
          if (isEqualMode) eqFillProg[i] = 1;
          else if (i === 0) oneFillProg = 1;
        }
        continue;
      }

      anyBadgeTraveling = true;
      setText(badge.txt, fracStr);
      setAttr(badge.rect, 'width', plateW);
      setAttr(badge.rect, 'x', -plateW / 2);

      // Highlighting: orange only for the active probability signal
      if (isZero) {
        setAttr(badge.rect, 'fill', 'var(--sk-pale)');
        setAttr(badge.rect, 'stroke', 'var(--sk-pale-border)');
      } else {
        setAttr(badge.rect, 'fill', 'var(--sk-accent-soft)');
        setAttr(badge.rect, 'stroke', 'var(--sk-accent)');
      }

      let bx = CUP_CX[i];
      let by = LANE_Y;
      let op = 1;

      if (u < travelStart) {
        // Rise through the clear space above the cup rim.
        const p = easeOutCubic((u - riseStart) / (travelStart - riseStart));
        by = 443 + (LANE_Y - 443) * p;
        op = p;
      } else {
        const d = (u - travelStart) * PROB_SPEED;
        if (d <= distToNode) {
          bx = CUP_CX[i] + d;
          by = LANE_Y;
        } else {
          // Follow exact cubic Bezier curve into miniature row 1 or row 2
          const bFrac = clamp01((d - distToNode) / branchLen);
          if (isEqualMode) {
            bx = cubicBezier(1176, 1192, 1192, 1206, bFrac);
            by = cubicBezier(440, 440, 432, 432, bFrac);
            eqBranchHot = true;
          } else {
            bx = cubicBezier(1176, 1192, 1192, 1206, bFrac);
            by = cubicBezier(440, 440, 524, 524, bFrac);
            if (!isZero) oneBranchHot = true;
          }
          op = 1 - bFrac;
          if (bFrac > 0.35) {
            const f = easeOutCubic((bFrac - 0.35) / 0.65);
            if (isEqualMode) eqFillProg[i] = f;
            else if (i === 0) oneFillProg = f;
          }
        }
      }

      // Fade the badge before its right edge can touch the miniature cups.
      const dockClearance = clamp01((1150 - bx) / 30);
      setAttr(badge.group, 'opacity', (op * dockClearance).toFixed(3));
      setAttr(badge.group, 'transform',
        'translate(' + bx.toFixed(1) + ' ' + by.toFixed(1) + ')');
    }

    // Subtle flowing beads along the active conduit during hold state (keeps motion alive meaningfully)
    const inHold = u >= holdStart && !isClear;
    for (let i = 0; i < s.flowBeads.length; i++) {
      const bead = s.flowBeads[i];
      if (!inHold) {
        setAttr(bead, 'opacity', '0');
        continue;
      }
      const startX = isEqualMode ? CUP_CX[0] : CUP_CX[0];
      const totalD = (BRANCH_X - startX) + branchLen;
      const phase = ((t * 0.42 + i / s.flowBeads.length) % 1);
      const d = phase * totalD;
      let fx = startX + d;
      let fy = LANE_Y;
      let fop = 0.72;
      if (d > BRANCH_X - startX) {
        const bf = clamp01((d - (BRANCH_X - startX)) / branchLen);
        if (isEqualMode) {
          fx = cubicBezier(1176, 1192, 1192, 1206, bf);
          fy = cubicBezier(440, 440, 432, 432, bf);
        } else {
          fx = cubicBezier(1176, 1192, 1192, 1206, bf);
          fy = cubicBezier(440, 440, 524, 524, bf);
        }
        fop *= (1 - bf);
      } else if (d < 40) {
        fop *= d / 40;
      }
      setAttr(bead, 'cx', fx.toFixed(1));
      setAttr(bead, 'cy', fy.toFixed(1));
      setAttr(bead, 'fill', isEqualMode ? 'var(--sk-blue-mid)' : 'var(--sk-accent)');
      setAttr(bead, 'opacity', fop.toFixed(3));
    }

    // Branch path highlights (orange only while actively feeding)
    const eqActive = eqBranchHot || (anyBadgeTraveling && isEqualMode && u >= travelStart);
    const oneActive = oneBranchHot || (anyBadgeTraveling && !isEqualMode && u >= travelStart);
    setAttr(s.branchEqual, 'stroke', eqActive ? 'var(--sk-accent)' : (isEqualMode && inHold ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)'));
    setAttr(s.branchEqual, 'stroke-width', eqActive ? '5' : '4');
    setAttr(s.branchOne, 'stroke', oneActive ? 'var(--sk-accent)' : (!isEqualMode && inHold ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)'));
    setAttr(s.branchOne, 'stroke-width', oneActive ? '5' : '4');
    setAttr(s.branchNode, 'stroke', (eqActive || oneActive) ? 'var(--sk-accent)' : 'var(--sk-blue-line)');

    // ------------------------------------------------------------------
    // 3. Update right results panel (miniatures + calculated entropy values)
    // ------------------------------------------------------------------
    setAttr(s.resultEqualGroup, 'opacity', rowEqualOpacity.toFixed(2));
    setAttr(s.resultOneGroup, 'opacity', rowOneOpacity.toFixed(2));

    // Equal miniature bars (4 bars, each 2/8 -> 12 px tall)
    for (let i = 0; i < s.miniEqualBars.length; i++) {
      let c = 0;
      if (miniEqualStatic) {
        c = s.EQUAL_COUNTS[i];
      } else if (isEqualMode) {
        if (u >= holdStart) c = s.EQUAL_COUNTS[i];
        else if (u >= travelStart) c = s.EQUAL_COUNTS[i] * eqFillProg[i];
        else if (showEqualResult && u < riseStart) c = s.EQUAL_COUNTS[i];
        else c = 0;
      }
      const h = miniBarH(c);
      setAttr(s.miniEqualBars[i], 'y', miniBarY(c).toFixed(1));
      setAttr(s.miniEqualBars[i], 'height', h.toFixed(1));
      const barHot = isEqualMode && eqFillProg[i] > 0.05 && eqFillProg[i] < 0.99;
      setAttr(s.miniEqualBars[i], 'fill', barHot ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    }

    // One-bin miniature bar (1 bar, 8/8 -> 48 px tall)
    for (let i = 0; i < s.miniOneBars.length; i++) {
      let c = 0;
      if (miniOneStatic) {
        c = s.ONE_COUNTS[0];
      } else if (!isEqualMode) {
        if (u >= holdStart) c = s.ONE_COUNTS[0];
        else if (u >= travelStart) c = s.ONE_COUNTS[0] * oneFillProg;
        else if (showOneResult && u < riseStart) c = s.ONE_COUNTS[0];
        else c = 0;
      }
      const h = miniBarH(c);
      setAttr(s.miniOneBars[i], 'y', miniBarY(c).toFixed(1));
      setAttr(s.miniOneBars[i], 'height', h.toFixed(1));
      const barHot = !isEqualMode && oneFillProg > 0.05 && oneFillProg < 0.99;
      setAttr(s.miniOneBars[i], 'fill', barHot ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    }

    // Result numbers: "–" until calculated, pop cleanly in place on completion
    setText(s.resEqualText, showEqualResult ? s.H_EQUAL_STR : '–');
    setText(s.resOneText, showOneResult ? s.H_ONE_STR : '–');

    // Subtle single-shot completion pop & accent flash on the just-computed result
    let eqPop = 1;
    let eqColor = 'var(--sk-navy)';
    if (isEqualMode && u >= holdStart && u < holdStart + 0.55) {
      const p = (u - holdStart) / 0.55;
      eqPop = 1 + 0.14 * Math.sin(p * Math.PI) * (1 - p * 0.4);
      eqColor = p < 0.7 ? 'var(--sk-accent)' : 'var(--sk-navy)';
    }
    setAttr(s.resEqualText, 'fill', eqColor);
    setAttr(s.resEqualText, 'transform',
      eqPop === 1 ? '' : 'translate(1454 432) scale(' + eqPop.toFixed(3) + ') translate(-1454 -432)');

    let onePop = 1;
    let oneColor = 'var(--sk-navy)';
    if (!isEqualMode && u >= holdStart && u < holdStart + 0.55) {
      const p = (u - holdStart) / 0.55;
      onePop = 1 + 0.14 * Math.sin(p * Math.PI) * (1 - p * 0.4);
      oneColor = p < 0.7 ? 'var(--sk-accent)' : 'var(--sk-navy)';
    }
    setAttr(s.resOneText, 'fill', oneColor);
    setAttr(s.resOneText, 'transform',
      onePop === 1 ? '' : 'translate(1454 524) scale(' + onePop.toFixed(3) + ') translate(-1454 -524)');
  },

  dispose() {
    this._s = null;
  },
});

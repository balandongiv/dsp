Scene.register('shuffle-motor', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const $ = (id) => root.querySelector('#' + id);

    // Geometry constants matching scene.svg
    const PLOT_X = 474;
    const PLOT_W = 1154;
    const EARLY_Y0 = 310;
    const SHUF_Y0 = 504;
    const HALF_H = 54;
    const Y_MAX = 18;
    const COL_W = 2;
    const COLS_PER_PERIOD = Math.floor(PLOT_W / COL_W); // 577 columns = 1154 px
    const PIECE_COLS = 150; // 300 px per path piece
    const PIECE_W = PIECE_COLS * COL_W;

    // Bearing kinematics: shaft 1 rev / 2 s CW, cage at 0.42 * shaft speed, 8 balls
    const SHAFT_DEG_PER_S = 180;
    const CAGE_DEG_PER_S = SHAFT_DEG_PER_S * 0.42; // 75.6 deg/s
    const BALL_STEP_DEG = 45;
    const T_PASS = BALL_STEP_DEG / CAGE_DEG_PER_S; // ~0.595238 s per ball pass
    const BURST_PERIOD = 200; // samples between ring-downs in Signals.early
    const BURST_OFFSET = 50;  // first burst sample index
    const CYCLE_DUR = 8.4;    // 6-10 s cycle with >= 2.5 s hold
    const NUM_FLYERS = 12;

    // DOM references
    const els = {
      shaft: $('shuffle-motor-shaft-group'),
      cage: $('shuffle-motor-cage-group'),
      notchPulse: $('shuffle-motor-notch-pulse'),
      impactRing: $('shuffle-motor-impact-ring'),
      sensorLed: $('shuffle-motor-sensor-led'),
      cable: $('shuffle-motor-cable'),
      cablePulse: $('shuffle-motor-cable-pulse'),
      earlyStream: $('shuffle-motor-early-stream'),
      earlyTrace: $('shuffle-motor-early-trace'),
      earlyWindow: $('shuffle-motor-early-window'),
      earlyBurstHi: $('shuffle-motor-early-burst-hi'),
      earlyDots: $('shuffle-motor-early-dots'),
      shufStream: $('shuffle-motor-shuf-stream'),
      shufTrace: $('shuffle-motor-shuf-trace'),
      shufDots: $('shuffle-motor-shuf-dots'),
      statsHi: $('shuffle-motor-stats-hi'),
      statRms: $('shuffle-motor-stat-rms'),
      statKurt: $('shuffle-motor-stat-kurt'),
      statCf: $('shuffle-motor-stat-cf'),
      heightGuides: $('shuffle-motor-height-guides'),
      flightPaths: $('shuffle-motor-flight-paths'),
      flyers: $('shuffle-motor-flyers'),
      sampleTags: $('shuffle-motor-sample-tags'),
    };

    const st = {
      ready: false,
      els,
      step: 1,
      stepStartT: 0,
      N: 0,
      early: null,
      shuf: null,
      shufIdxByEarly: null,
      earlyPieces: [],
      shufPieces: [],
      numPieces: 0,
      lastPieceStart: -1,
      vScroll: 0,
      shiftBase: 0,
      cablePoints: [],
      statsText: { rms: '–', kurt: '–', cf: '–' },
      statsShown: false,
      ledActive: false,
      builtCycleIdx: -1,
      cycleData: null,
      pool: null,
      PLOT_X,
      PLOT_W,
      EARLY_Y0,
      SHUF_Y0,
      HALF_H,
      Y_MAX,
      PIECE_W,
      SHAFT_DEG_PER_S,
      CAGE_DEG_PER_S,
      BALL_STEP_DEG,
      T_PASS,
      BURST_PERIOD,
      BURST_OFFSET,
      CYCLE_DUR,
      NUM_FLYERS,
    };
    this._st = st;

    if (els.cable && typeof els.cable.getTotalLength === 'function') {
      const length = els.cable.getTotalLength();
      const segments = Math.ceil(length / 3);
      if (segments > 0) {
        st.cablePoints = Array.from(
          { length: segments + 1 }, (_, i) => els.cable.getPointAtLength(i * length / segments),
        );
      }
    }

    // Require global Signals without fabricating fallback data
    if (typeof Signals === 'undefined' || !Signals.early || !Signals.shuffled) {
      throw new Error('shuffle-motor requires the shared early and shuffled records');
    }

    const early = Signals.early;
    const shuf = Signals.shuffled;
    const N = early.length;
    if (N !== shuf.length || N < 100) {
      throw new Error('shuffle-motor requires two equal-length records');
    }

    st.N = N;
    st.early = early;
    st.shuf = shuf;
    // Synchronize scroll speed so 1 burst period (200 samples) enters per ball pass (~30x slow-motion)
    st.vScroll = ((BURST_PERIOD / N) * PLOT_W) / T_PASS;
    // Align initial shift so a burst enters the right edge right after the cable pulse arrives
    st.shiftBase = (BURST_OFFSET / N) * PLOT_W;

    // Unified coordinate mapping functions
    function idxToRelX(idx) {
      return (idx / N) * PLOT_W;
    }
    function valToEarlyY(v) {
      const c = Math.max(-Y_MAX, Math.min(Y_MAX, v));
      return EARLY_Y0 - (c / Y_MAX) * HALF_H;
    }
    function valToShufY(v) {
      const c = Math.max(-Y_MAX, Math.min(Y_MAX, v));
      return SHUF_Y0 - (c / Y_MAX) * HALF_H;
    }
    st.idxToRelX = idxToRelX;
    st.valToEarlyY = valToEarlyY;
    st.valToShufY = valToShufY;

    // Compute RMS, kurtosis (3 for normal), and crest factor once from the full record
    function computeFeatures(arr, len) {
      let sum = 0;
      let sumSq = 0;
      let peak = 0;
      for (let i = 0; i < len; i++) {
        const v = arr[i];
        sum += v;
        sumSq += v * v;
        const av = Math.abs(v);
        if (av > peak) peak = av;
      }
      const mean = sum / len;
      const rms = Math.sqrt(sumSq / len);
      let m2 = 0;
      let m4 = 0;
      for (let i = 0; i < len; i++) {
        const d = arr[i] - mean;
        const d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
      }
      m2 /= len;
      m4 /= len;
      const kurt = m2 > 0 ? m4 / (m2 * m2) : 0;
      const cf = rms > 0 ? peak / rms : 0;
      return { rms, kurt, cf };
    }

    const feat = computeFeatures(early, N);
    st.statsText = {
      rms: feat.rms.toFixed(2) + ' m/s²',
      kurt: feat.kurt.toFixed(1),
      cf: feat.cf.toFixed(1),
    };

    // Build 1-to-1 permutation map from early index -> shuffled index with identical value
    function buildShuffleMap(src, dst, len) {
      const map = new Map();
      for (let j = 0; j < len; j++) {
        const v = dst[j];
        let bucket = map.get(v);
        if (!bucket) {
          bucket = [];
          map.set(v, bucket);
        }
        bucket.push(j);
      }
      const mapping = new Int32Array(len);
      for (let i = 0; i < len; i++) {
        const bucket = map.get(src[i]);
        if (!bucket || bucket.length === 0) {
          throw new Error('Shuffled record must contain exactly the same values as the early record');
        }
        mapping[i] = bucket.pop();
      }
      return mapping;
    }

    st.shufIdxByEarly = buildShuffleMap(early, shuf, N);

    // Build 2 px min/max column path pieces across 2 tiled periods (for seamless scrolling)
    function buildPathPieces(arr, valToY) {
      const totalCols = COLS_PER_PERIOD * 2;
      const pieces = [];
      for (let pStart = 0; pStart < totalCols; pStart += PIECE_COLS) {
        const pEnd = Math.min(totalCols, pStart + PIECE_COLS);
        const segs = [];
        for (let c = pStart; c < pEnd; c++) {
          const cMod = c % COLS_PER_PERIOD;
          const i0 = Math.floor((cMod / COLS_PER_PERIOD) * N);
          const i1 = Math.max(i0 + 1, Math.floor(((cMod + 1) / COLS_PER_PERIOD) * N));
          let mn = arr[i0];
          let mx = arr[i0];
          for (let k = i0 + 1; k < i1 && k < N; k++) {
            const v = arr[k];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
          }
          const x = PLOT_X + c * COL_W;
          const yTop = valToY(mx);
          const yBot = Math.max(yTop + 1, valToY(mn));
          // Paint one 2 px min/max column without joining neighbouring peaks.
          segs.push('M' + x + ' ' + yTop.toFixed(1) + 'h' + COL_W + 'V' + yBot.toFixed(1) + 'h-' + COL_W + 'Z');
        }
        pieces.push(segs.join(' '));
      }
      return pieces;
    }

    st.earlyPieces = buildPathPieces(early, valToEarlyY);
    st.shufPieces = buildPathPieces(shuf, valToShufY);
    st.numPieces = st.earlyPieces.length;

    // Pre-create reusable SVG elements once in setup (never create elements in draw)
    function mk(tag, attrs) {
      const el = document.createElementNS(NS, tag);
      for (const k in attrs) el.setAttribute(k, attrs[k]);
      return el;
    }

    const earlyStems = [];
    const earlyDots = [];
    const shufStems = [];
    const shufDots = [];
    const flightPaths = [];
    const flyerDots = [];
    const flyerRings = [];
    const earlyTickGuides = [];
    const shufTickGuides = [];

    for (let k = 0; k < NUM_FLYERS; k++) {
      const eStem = mk('line', {
        x1: '0', y1: String(EARLY_Y0), x2: '0', y2: String(EARLY_Y0),
        stroke: 'var(--sk-accent)', 'stroke-width': '2.4', 'stroke-linecap': 'round', opacity: '0',
      });
      const eDot = mk('circle', {
        cx: '0', cy: String(EARLY_Y0), r: '5',
        fill: 'var(--sk-accent)', stroke: 'var(--sk-card)', 'stroke-width': '1.8', opacity: '0',
      });
      els.earlyDots.appendChild(eStem);
      els.earlyDots.appendChild(eDot);
      earlyStems.push(eStem);
      earlyDots.push(eDot);

      const sStem = mk('line', {
        x1: '0', y1: String(SHUF_Y0), x2: '0', y2: String(SHUF_Y0),
        stroke: 'var(--sk-accent)', 'stroke-width': '2.4', 'stroke-linecap': 'round', opacity: '0',
      });
      const sDot = mk('circle', {
        cx: '0', cy: String(SHUF_Y0), r: '5',
        fill: 'var(--sk-accent)', stroke: 'var(--sk-card)', 'stroke-width': '1.8', opacity: '0',
      });
      els.shufDots.appendChild(sStem);
      els.shufDots.appendChild(sDot);
      shufStems.push(sStem);
      shufDots.push(sDot);

      const fPath = mk('path', {
        d: '', fill: 'none', stroke: 'var(--sk-accent)', 'stroke-width': '2.2',
        'stroke-linecap': 'round', opacity: '0',
      });
      els.flightPaths.appendChild(fPath);
      flightPaths.push(fPath);

      const fRing = mk('circle', {
        cx: '0', cy: '0', r: '9.5',
        fill: 'var(--sk-accent-soft)', stroke: 'var(--sk-accent)', 'stroke-width': '1.8', opacity: '0',
      });
      const fDot = mk('circle', {
        cx: '0', cy: '0', r: '5.5',
        fill: 'var(--sk-accent)', stroke: 'var(--sk-card)', 'stroke-width': '2', opacity: '0',
      });
      els.flyers.appendChild(fRing);
      els.flyers.appendChild(fDot);
      flyerRings.push(fRing);
      flyerDots.push(fDot);

      const eGuide = mk('line', {
        x1: '0', y1: '0', x2: '0', y2: '0',
        stroke: 'var(--sk-accent)', 'stroke-width': '1.8', 'stroke-dasharray': '4 4', opacity: '0',
      });
      const sGuide = mk('line', {
        x1: '0', y1: '0', x2: '0', y2: '0',
        stroke: 'var(--sk-accent)', 'stroke-width': '1.8', 'stroke-dasharray': '4 4', opacity: '0',
      });
      els.heightGuides.appendChild(eGuide);
      els.heightGuides.appendChild(sGuide);
      earlyTickGuides.push(eGuide);
      shufTickGuides.push(sGuide);
    }

    // Step 3 timing-cue vertical line comparing ordered Early arrival with Shuffled scope
    const timingCueLine = mk('line', {
      x1: '0', y1: String(EARLY_Y0 - HALF_H), x2: '0', y2: String(SHUF_Y0 + HALF_H),
      stroke: 'var(--sk-accent)', 'stroke-width': '2.6', 'stroke-dasharray': '7 6', opacity: '0',
    });
    const timingCueDot = mk('circle', {
      cx: '0', cy: String(SHUF_Y0), r: '7',
      fill: 'var(--sk-card)', stroke: 'var(--sk-accent)', 'stroke-width': '2.8', opacity: '0',
    });
    els.heightGuides.appendChild(timingCueLine);
    els.heightGuides.appendChild(timingCueDot);

    st.pool = {
      earlyStems,
      earlyDots,
      shufStems,
      shufDots,
      flightPaths,
      flyerDots,
      flyerRings,
      earlyTickGuides,
      shufTickGuides,
      timingCueLine,
      timingCueDot,
    };

    // Initialize stats as "–" until calculated/revealed
    if (els.statRms) els.statRms.textContent = '–';
    if (els.statKurt) els.statKurt.textContent = '–';
    if (els.statCf) els.statCf.textContent = '–';

    st.ready = true;
  },

  step(n, api) {
    const st = this._st;
    if (!st) return;
    st.step = Math.max(1, Math.min(3, n));
    st.builtCycleIdx = -1;
    st.stepStartT = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
  },

  draw(api, t) {
    const st = this._st;
    if (!st || !st.ready) return;

    const els = st.els;
    const pool = st.pool;
    const N = st.N;
    const PLOT_X = st.PLOT_X;
    const PLOT_W = st.PLOT_W;

    function mod(a, b) {
      return ((a % b) + b) % b;
    }
    function clamp01(v) {
      return v < 0 ? 0 : v > 1 ? 1 : v;
    }
    function easeInOutCubic(u) {
      return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
    }

    // 1. Bearing rotation (shaft 180 deg/s CW, cage 75.6 deg/s CW)
    const shaftDeg = (t * st.SHAFT_DEG_PER_S) % 360;
    const cageDeg = (t * st.CAGE_DEG_PER_S) % 360;
    els.shaft.setAttribute('transform', 'rotate(' + shaftDeg.toFixed(2) + ' 214 360)');
    els.cage.setAttribute('transform', 'rotate(' + cageDeg.toFixed(2) + ' 214 360)');

    // 2. Notch impact pulse, sensor LED, and cable signal pulse on every ball pass
    const passPhase = mod(t, st.T_PASS) / st.T_PASS; // 0 right as a ball hits the 6 o'clock notch
    const notchIntensity = passPhase < 0.38 ? Math.pow(1 - passPhase / 0.38, 1.8) : 0;
    els.notchPulse.setAttribute('opacity', notchIntensity.toFixed(3));
    els.impactRing.setAttribute('r', (13 + (1 - notchIntensity) * 14).toFixed(1));

    const ledOn = passPhase < 0.24;
    if (ledOn !== st.ledActive) {
      st.ledActive = ledOn;
      els.sensorLed.setAttribute('fill', ledOn ? 'var(--sk-accent)' : 'var(--sk-pale-border)');
    }

    if (st.cablePoints.length > 0) {
      const pulseDur = 0.36;
      if (passPhase < pulseDur) {
        const u = passPhase / pulseDur;
        const index = Math.round(u * (st.cablePoints.length - 1));
        const pt = st.cablePoints[index];
        els.cablePulse.setAttribute('cx', pt.x.toFixed(1));
        els.cablePulse.setAttribute('cy', pt.y.toFixed(1));
        const op = u < 0.12 ? u / 0.12 : u > 0.85 ? (1 - u) / 0.15 : 1;
        els.cablePulse.setAttribute('opacity', op.toFixed(3));
      } else {
        els.cablePulse.setAttribute('opacity', '0');
      }
    }

    // 3. Smooth left-scrolling traces using prebuilt 300 px min/max path pieces
    const totalScroll = st.shiftBase + t * st.vScroll;
    const shift = mod(totalScroll, PLOT_W);
    const pStart = Math.floor(shift / st.PIECE_W);

    if (pStart !== st.lastPieceStart) {
      st.lastPieceStart = pStart;
      const pEnd = Math.min(st.numPieces - 1, Math.floor((shift + PLOT_W + st.PIECE_W) / st.PIECE_W));
      const eStr = st.earlyPieces.slice(pStart, pEnd + 1).join(' ');
      const sStr = st.shufPieces.slice(pStart, pEnd + 1).join(' ');
      els.earlyTrace.setAttribute('d', eStr);
      els.shufTrace.setAttribute('d', sStr);
    }

    const streamTx = 'translate(' + (-shift).toFixed(2) + ' 0)';
    els.earlyStream.setAttribute('transform', streamTx);
    els.shufStream.setAttribute('transform', streamTx);

    // 4. Cycle setup: pick one ring-down burst and 12 matched (early -> shuffled) samples once per cycle
    const stepElapsed = Math.max(0, t - st.stepStartT);
    const cycleIdx = Math.floor(stepElapsed / st.CYCLE_DUR);
    const cycleT = stepElapsed - cycleIdx * st.CYCLE_DUR;

    if (cycleIdx !== st.builtCycleIdx) {
      st.builtCycleIdx = cycleIdx;
      const t0 = st.stepStartT + cycleIdx * st.CYCLE_DUR;
      const shift0 = mod(st.shiftBase + t0 * st.vScroll, PLOT_W);
      const cycleTravel = st.CYCLE_DUR * st.vScroll;

      const screenXAt0 = (idx) => PLOT_X + mod(st.idxToRelX(idx) - shift0, PLOT_W);

      // Find the ring-down burst near the right side of the Early scope (target x ~ 1380)
      let bestBurst = st.BURST_OFFSET;
      let bestScore = Infinity;
      const targetX = PLOT_X + PLOT_W - 220;
      for (let b = st.BURST_OFFSET; b < N - 70; b += st.BURST_PERIOD) {
        const bx = screenXAt0(b);
        if (bx >= PLOT_X + cycleTravel + 80 && bx <= PLOT_X + PLOT_W - 70) {
          const dist = Math.abs(bx - targetX);
          if (dist < bestScore) {
            bestScore = dist;
            bestBurst = b;
          }
        }
      }

      // Build orange burst highlight path (real samples of this ring-down)
      const burstLen = 70;
      const bSegs = [];
      let minBx = Infinity;
      let maxBx = -Infinity;
      for (let off = 0; off < burstLen; off++) {
        const idx = (bestBurst + off) % N;
        const bx = screenXAt0(idx);
        const by = st.valToEarlyY(st.early[idx]);
        if (bx < minBx) minBx = bx;
        if (bx > maxBx) maxBx = bx;
        bSegs.push((off === 0 ? 'M' : 'L') + bx.toFixed(1) + ' ' + by.toFixed(1));
      }
      els.earlyBurstHi.setAttribute('d', bSegs.join(' '));

      const winPad = 8;
      const winX = Math.max(PLOT_X, minBx - winPad);
      const winW = Math.max(22, (maxBx - minBx) + winPad * 2);
      els.earlyWindow.setAttribute('x', winX.toFixed(1));
      els.earlyWindow.setAttribute('width', winW.toFixed(1));

      // Select 12 high-amplitude samples from this ring-down whose shuffled landing x stays inside scope
      const minSafeShufX = PLOT_X + cycleTravel + 22;
      const maxSafeShufX = PLOT_X + PLOT_W - 22;
      const candidates = [];
      for (let off = 0; off < burstLen; off++) {
        const i = (bestBurst + off) % N;
        const j = st.shufIdxByEarly[i];
        if (j < 0) continue;
        const x0 = screenXAt0(i);
        const x1 = screenXAt0(j);
        if (x1 >= minSafeShufX && x1 <= maxSafeShufX) {
          candidates.push({ i, j, v: st.early[i], absV: Math.abs(st.early[i]), x0, x1 });
        }
      }
      candidates.sort((a, b) => b.absV - a.absV);

      const chosen = [];
      for (let c = 0; c < candidates.length && chosen.length < st.NUM_FLYERS; c++) {
        const cand = candidates[c];
        let tooClose = false;
        for (let m = 0; m < chosen.length; m++) {
          if (Math.abs(chosen[m].x1 - cand.x1) < 22) {
            tooClose = true;
            break;
          }
        }
        if (!tooClose) chosen.push(cand);
      }
      // Fill if spacing filter left fewer than 12
      for (let c = 0; c < candidates.length && chosen.length < st.NUM_FLYERS; c++) {
        if (chosen.indexOf(candidates[c]) === -1) chosen.push(candidates[c]);
      }
      chosen.sort((a, b) => a.i - b.i);

      // Populate cycle SVG geometry once (all shifted together by dx each frame)
      const items = [];
      for (let k = 0; k < st.NUM_FLYERS; k++) {
        const item = chosen[k];
        if (!item) {
          pool.flightPaths[k].setAttribute('d', '');
          items.push(null);
          continue;
        }
        const x0 = item.x0;
        const y0 = st.valToEarlyY(item.v);
        const x1 = item.x1;
        const y1 = st.valToShufY(st.shuf[item.j]);
        const cx1 = x0;
        const cy1 = y0 + 84;
        const cx2 = x1;
        const cy2 = y1 - 84;

        const dStr =
          'M' + x0.toFixed(1) + ' ' + y0.toFixed(1) +
          ' C' + cx1.toFixed(1) + ' ' + cy1.toFixed(1) +
          ' ' + cx2.toFixed(1) + ' ' + cy2.toFixed(1) +
          ' ' + x1.toFixed(1) + ' ' + y1.toFixed(1);

        pool.flightPaths[k].setAttribute('d', dStr);
        const pathLen = typeof pool.flightPaths[k].getTotalLength === 'function'
          ? pool.flightPaths[k].getTotalLength()
          : 260;
        pool.flightPaths[k].setAttribute('stroke-dasharray', pathLen.toFixed(1));

        pool.earlyStems[k].setAttribute('x1', x0.toFixed(1));
        pool.earlyStems[k].setAttribute('x2', x0.toFixed(1));
        pool.earlyStems[k].setAttribute('y1', String(st.EARLY_Y0));
        pool.earlyStems[k].setAttribute('y2', y0.toFixed(1));
        pool.earlyDots[k].setAttribute('cx', x0.toFixed(1));
        pool.earlyDots[k].setAttribute('cy', y0.toFixed(1));

        pool.shufStems[k].setAttribute('x1', x1.toFixed(1));
        pool.shufStems[k].setAttribute('x2', x1.toFixed(1));
        pool.shufStems[k].setAttribute('y1', String(st.SHUF_Y0));
        pool.shufStems[k].setAttribute('y2', y1.toFixed(1));
        pool.shufDots[k].setAttribute('cx', x1.toFixed(1));
        pool.shufDots[k].setAttribute('cy', y1.toFixed(1));

        // Short horizontal height-comparison ticks at the exact sample value on both scopes
        pool.earlyTickGuides[k].setAttribute('x1', (x0 - 12).toFixed(1));
        pool.earlyTickGuides[k].setAttribute('x2', (x0 + 12).toFixed(1));
        pool.earlyTickGuides[k].setAttribute('y1', y0.toFixed(1));
        pool.earlyTickGuides[k].setAttribute('y2', y0.toFixed(1));

        pool.shufTickGuides[k].setAttribute('x1', (x1 - 12).toFixed(1));
        pool.shufTickGuides[k].setAttribute('x2', (x1 + 12).toFixed(1));
        pool.shufTickGuides[k].setAttribute('y1', y1.toFixed(1));
        pool.shufTickGuides[k].setAttribute('y2', y1.toFixed(1));

        items.push({ x0, y0, cx1, cy1, cx2, cy2, x1, y1, pathLen });
      }

      const burstCenterX = (minBx + maxBx) * 0.5;
      pool.timingCueLine.setAttribute('x1', burstCenterX.toFixed(1));
      pool.timingCueLine.setAttribute('x2', burstCenterX.toFixed(1));
      pool.timingCueDot.setAttribute('cx', burstCenterX.toFixed(1));

      st.cycleData = { items, burstCenterX };
    }

    // 5. Translate cycle-locked layers smoothly with the scrolling scopes
    const dx = -cycleT * st.vScroll;
    const cycleTx = 'translate(' + dx.toFixed(2) + ' 0)';
    els.earlyWindow.setAttribute('transform', cycleTx);
    els.earlyBurstHi.setAttribute('transform', cycleTx);
    els.earlyDots.setAttribute('transform', cycleTx);
    els.shufDots.setAttribute('transform', cycleTx);
    els.flightPaths.setAttribute('transform', cycleTx);
    els.flyers.setAttribute('transform', cycleTx);
    els.heightGuides.setAttribute('transform', cycleTx);

    // 6. Animate ring-down highlight, sample flights, hold (>= 2.5 s), and step-specific cues
    const isStep1 = st.step === 1;
    const isStep2 = st.step === 2;
    const isStep3 = st.step === 3;

    // Cycle timeline (8.4 s total):
    // 0.0 - 0.8 s: ring-down highlighted in Early scope (in Step 3, extended to 2.0 s to spotlight ordered arrival)
    // flight phase: 12 samples fly along curved paths at unchanged heights
    // hold phase: >= 2.8 s holding landed state so students can read and compare
    // 7.8 - 8.4 s: smooth fade out before next cycle
    const fadeIn = clamp01(cycleT / 0.45);
    const fadeOut = cycleT > 7.75 ? clamp01((st.CYCLE_DUR - cycleT) / 0.65) : 1;
    const env = fadeIn * fadeOut;

    const flightStart = isStep3 ? 2.1 : 0.85;
    const staggerSpan = 1.45;
    const oneFlightDur = 1.25; // All 12 landed by ~3.55 s (Step 1/2) or ~4.8 s (Step 3) -> 2.95+ s hold

    els.earlyWindow.setAttribute('opacity', (env * (isStep3 ? 0.92 : 0.72)).toFixed(3));
    els.earlyBurstHi.setAttribute('opacity', env.toFixed(3));

    const setChanged = (node, attribute, value) => {
      if (node.getAttribute(attribute) !== value) {
        node.setAttribute(attribute, value);
      }
    };
    const items = st.cycleData ? st.cycleData.items : [];
    for (let k = 0; k < st.NUM_FLYERS; k++) {
      const it = items[k];
      if (!it) {
        for (const group of [pool.earlyDots, pool.earlyStems, pool.shufDots, pool.shufStems,
          pool.earlyTickGuides, pool.shufTickGuides, pool.flyerDots, pool.flyerRings]) {
          setChanged(group[k], 'opacity', '0');
        }
        continue;
      }

      const myStart = flightStart + (k / Math.max(1, st.NUM_FLYERS - 1)) * staggerSpan;
      const rawU = (cycleT - myStart) / oneFlightDur;
      const u = clamp01(rawU);
      const eu = easeInOutCubic(u);

      // Early source dots & stems stay visible throughout the cycle
      const earlyOp = env;
      setChanged(pool.earlyDots[k], 'opacity', earlyOp.toFixed(3));
      setChanged(pool.earlyStems[k], 'opacity', (earlyOp * (isStep2 ? 0.95 : 0.65)).toFixed(3));

      // Shuffled destination dots & stems appear as each sample arrives
      const landed = rawU >= 0.96 ? clamp01((rawU - 0.96) / 0.12) : 0;
      const shufOp = landed * fadeOut;
      setChanged(pool.shufDots[k], 'opacity', shufOp.toFixed(3));
      setChanged(pool.shufStems[k], 'opacity', (shufOp * (isStep2 ? 0.95 : 0.7)).toFixed(3));

      // Height-comparison ticks emphasize identical displacement from zero (strongest in Step 2)
      const guideWeight = isStep2 ? 0.85 : isStep1 ? 0.45 : 0.35;
      setChanged(pool.earlyTickGuides[k], 'opacity', (earlyOp * guideWeight).toFixed(3));
      setChanged(pool.shufTickGuides[k], 'opacity', (shufOp * guideWeight).toFixed(3));

      // Curved flight path draws behind the flying sample and softens during hold
      const pathOp = rawU > 0 ? (rawU < 1 ? 0.78 : 0.34) * fadeOut : 0;
      setChanged(pool.flightPaths[k], 'opacity', pathOp.toFixed(3));
      setChanged(pool.flightPaths[k], 'stroke-dashoffset', (it.pathLen * (1 - eu)).toFixed(1));

      // Flying sample dot + soft orange halo
      if (rawU > 0 && rawU < 1) {
        const mt = 1 - eu;
        const bx = mt * mt * mt * it.x0 + 3 * mt * mt * eu * it.cx1 + 3 * mt * eu * eu * it.cx2 + eu * eu * eu * it.x1;
        const by = mt * mt * mt * it.y0 + 3 * mt * mt * eu * it.cy1 + 3 * mt * eu * eu * it.cy2 + eu * eu * eu * it.y1;
        const flyOp = fadeOut;
        pool.flyerDots[k].setAttribute('cx', bx.toFixed(1));
        pool.flyerDots[k].setAttribute('cy', by.toFixed(1));
        setChanged(pool.flyerDots[k], 'opacity', flyOp.toFixed(3));
        pool.flyerRings[k].setAttribute('cx', bx.toFixed(1));
        pool.flyerRings[k].setAttribute('cy', by.toFixed(1));
        setChanged(pool.flyerRings[k], 'opacity', (flyOp * 0.75).toFixed(3));
      } else {
        setChanged(pool.flyerDots[k], 'opacity', '0');
        setChanged(pool.flyerRings[k], 'opacity', '0');
      }
    }

    // Step 3 timing-cue vertical guide: highlights that the ordered ring-down arrives only on Early
    if (isStep3) {
      const cueFade = cycleT < 2.6 ? clamp01(cycleT / 0.35) : clamp01((3.6 - cycleT) / 1.0);
      const cueOp = cueFade * fadeOut * 0.85;
      pool.timingCueLine.setAttribute('opacity', cueOp.toFixed(3));
      pool.timingCueDot.setAttribute('opacity', cueOp.toFixed(3));
    } else {
      pool.timingCueLine.setAttribute('opacity', '0');
      pool.timingCueDot.setAttribute('opacity', '0');
    }

    // 7. Common stats plate: show "–" briefly until first samples land in Step 1, then real calculated values
    const shouldShowStats = st.step >= 2 || stepElapsed >= 1.8;
    if (shouldShowStats !== st.statsShown) {
      st.statsShown = shouldShowStats;
      els.statRms.textContent = shouldShowStats ? st.statsText.rms : '–';
      els.statKurt.textContent = shouldShowStats ? st.statsText.kurt : '–';
      els.statCf.textContent = shouldShowStats ? st.statsText.cf : '–';
    }

    // Gentle orange highlight on the shared stats plate in Step 2 (comparing matched full-window features)
    if (isStep2) {
      const pulse = 0.52 + 0.38 * (0.5 + 0.5 * Math.sin((t - st.stepStartT) * 2.4));
      els.statsHi.setAttribute('opacity', pulse.toFixed(3));
    } else if (isStep1 && shouldShowStats && t < 3.4) {
      const introGlow = Math.sin(clamp01((t - 1.8) / 1.6) * Math.PI) * 0.7;
      els.statsHi.setAttribute('opacity', introGlow.toFixed(3));
    } else {
      els.statsHi.setAttribute('opacity', '0');
    }
  },

  dispose() {
    const st = this._st;
    if (!st || !st.els) return;
    const clear = (el) => {
      if (!el) return;
      while (el.firstChild) el.removeChild(el.firstChild);
    };
    clear(st.els.earlyDots);
    clear(st.els.shufDots);
    clear(st.els.heightGuides);
    clear(st.els.flightPaths);
    clear(st.els.flyers);
    clear(st.els.sampleTags);
    this._st = null;
  },
});

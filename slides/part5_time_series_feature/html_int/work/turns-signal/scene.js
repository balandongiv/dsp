(function () {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const ID = 'turns-signal';

  // Exact single-source-of-truth coordinate mappings matching the SVG artwork
  const X0 = 240;
  const X_STEP = 200;
  const PLOT_Y0 = 486;
  const PLOT_SCALE = 38;       // px per m/s² on upper signal plot
  const BASIN_Y0 = 732;
  const BASIN_SCALE = 50;      // px per m/s² in tide basin

  const THRESHOLDS = [1, 2, 3];
  const COL_X = [1244, 1472, 1700];
  const COL_Y = 486;
  const SOCKET_DX = [-74, -42, -10];
  const FLAG_COL_SCALE = 0.78;
  const FLAG_TURN_SCALE = 0.90;

  const POST_W = 32;
  const POST_HALF_GAP = 4;     // left post: [cx-36, cx-4], right post: [cx+4, cx+36]

  const CYCLE_1 = 9.6;         // Step 1 cycle: 6–10 s, holds finished state 2.65 s
  const CYCLE_2 = 9.0;         // Step 2 cycle: smooth tour across rails 2 → 3 → 1 → 2

  let state = null;
  let selectionEvents;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

  function easeInOutCubic(t) {
    t = clamp(t, 0, 1);
    return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
  }

  function easeOutCubic(t) {
    t = clamp(t, 0, 1);
    return 1 - Math.pow(1 - t, 3);
  }

  function easeOutBack(t) {
    t = clamp(t, 0, 1);
    const c1 = 1.70158;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(t - 1, 3) + c1 * Math.pow(t - 1, 2);
  }

  function xOf(i) {
    return X0 + i * X_STEP;
  }

  function yPlot(val) {
    return PLOT_Y0 - val * PLOT_SCALE;
  }

  function yBasin(val) {
    return BASIN_Y0 - val * BASIN_SCALE;
  }

  function makeEl(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, String(attrs[k]));
        }
      }
    }
    if (parent) parent.appendChild(el);
    return el;
  }

  function clearGroup(el) {
    if (!el) return;
    while (el.firstChild) el.removeChild(el.firstChild);
  }

  // Tiny attribute cache so draw() never sends redundant DOM writes
  function setAttr(el, name, val, cache, key) {
    const str = String(val);
    if (cache[key] !== str) {
      cache[key] = str;
      el.setAttribute(name, str);
    }
  }

  function setText(el, str, cache, key) {
    if (cache[key] !== str) {
      cache[key] = str;
      el.textContent = str;
    }
  }

  // Extended seamless horizontal wave path (exact 180 px period matching SVG phase)
  function buildWavePath(baseY, firstCpOffset, closeBottom) {
    let d = 'M-60 ' + baseY + ' Q-15 ' + (baseY + firstCpOffset) + ' 30 ' + baseY;
    for (let x = 120; x <= 1380; x += 90) {
      d += ' T' + x + ' ' + baseY;
    }
    if (closeBottom) {
      d += ' V260 H-60 Z';
    }
    return d;
  }

  function createPostGroup(px, mag, parent) {
    const g = makeEl('g', { opacity: '0' }, parent);
    const yTop = yBasin(mag);
    const h = BASIN_Y0 - yTop;

    const pulse = makeEl('rect', {
      x: px - 5,
      y: yTop - 5,
      width: POST_W + 10,
      height: h + 8,
      rx: 6,
      fill: 'none',
      stroke: 'var(--sk-accent)',
      'stroke-width': 3.5,
      opacity: '0',
    }, g);

    const body = makeEl('rect', {
      x: px,
      y: yTop,
      width: POST_W,
      height: h,
      rx: 3,
      fill: 'var(--sk-blue-mid)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 3.5,
      'stroke-linejoin': 'round',
    }, g);

    const shade = makeEl('rect', {
      x: px + POST_W - 10,
      y: yTop + 2,
      width: 8,
      height: Math.max(0, h - 4),
      rx: 1,
      fill: 'var(--sk-blue-band)',
    }, g);

    const ticks = [];
    for (let m = 1; m < mag; m++) {
      ticks.push(makeEl('line', {
        x1: px + 2,
        y1: yBasin(m),
        x2: px + POST_W - 2,
        y2: yBasin(m),
        stroke: 'var(--sk-pale)',
        'stroke-width': 2,
      }, g));
    }

    const cap = makeEl('line', {
      x1: px + 2,
      y1: yTop,
      x2: px + POST_W - 2,
      y2: yTop,
      stroke: 'var(--sk-navy)',
      'stroke-width': 4,
      'stroke-linecap': 'round',
    }, g);

    return { g, pulse, body, shade, ticks, cap, mag, x: px, yTop, h, muted: null };
  }

  function stylePost(post, muted, cache, prefix) {
    if (post.muted === muted) return;
    post.muted = muted;
    if (muted) {
      setAttr(post.body, 'fill', 'var(--sk-pale-strong)', cache, prefix + 'bf');
      setAttr(post.body, 'stroke', 'var(--sk-blue-line)', cache, prefix + 'bs');
      setAttr(post.shade, 'fill', 'var(--sk-pale)', cache, prefix + 'sf');
      setAttr(post.cap, 'stroke', 'var(--sk-blue-line)', cache, prefix + 'cs');
      for (let i = 0; i < post.ticks.length; i++) {
        setAttr(post.ticks[i], 'stroke', 'var(--sk-pale-border)', cache, prefix + 't' + i);
      }
    } else {
      setAttr(post.body, 'fill', 'var(--sk-blue-mid)', cache, prefix + 'bf');
      setAttr(post.body, 'stroke', 'var(--sk-navy)', cache, prefix + 'bs');
      setAttr(post.shade, 'fill', 'var(--sk-blue-band)', cache, prefix + 'sf');
      setAttr(post.cap, 'stroke', 'var(--sk-navy)', cache, prefix + 'cs');
      for (let i = 0; i < post.ticks.length; i++) {
        setAttr(post.ticks[i], 'stroke', 'var(--sk-pale)', cache, prefix + 't' + i);
      }
    }
  }

  function createTurnFlag(fx, fy, parent) {
    const outer = makeEl('g', { transform: 'translate(' + fx + ' ' + fy + ')', opacity: '0' }, parent);
    const socket = makeEl('circle', {
      cx: 0,
      cy: 0,
      r: 4,
      fill: 'var(--sk-navy)',
    }, outer);
    const swing = makeEl('g', { transform: 'scale(' + FLAG_TURN_SCALE + ')' }, outer);
    const pole = makeEl('line', {
      x1: 0,
      y1: 0,
      x2: 0,
      y2: -46,
      stroke: 'var(--sk-navy)',
      'stroke-width': 3.5,
      'stroke-linecap': 'round',
    }, swing);
    const cloth = makeEl('path', {
      d: 'M0 -44 L30 -34 L0 -23 Z',
      fill: 'var(--sk-accent)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.5,
      'stroke-linejoin': 'round',
    }, swing);
    const finial = makeEl('circle', {
      cx: 0,
      cy: -46,
      r: 3,
      fill: 'var(--sk-navy)',
    }, swing);
    return { outer, socket, swing, pole, cloth, finial, fx, fy, dryMode: null };
  }

  function styleTurnFlag(fl, drowned, cache, prefix) {
    if (fl.dryMode === drowned) return;
    fl.dryMode = drowned;
    if (drowned) {
      setAttr(fl.pole, 'stroke', 'var(--sk-blue-line)', cache, prefix + 'ps');
      setAttr(fl.cloth, 'fill', 'var(--sk-pale)', cache, prefix + 'cf');
      setAttr(fl.cloth, 'stroke', 'var(--sk-blue-line)', cache, prefix + 'cs');
      setAttr(fl.finial, 'fill', 'var(--sk-blue-line)', cache, prefix + 'ff');
      setAttr(fl.socket, 'fill', 'var(--sk-blue-line)', cache, prefix + 'ss');
    } else {
      setAttr(fl.pole, 'stroke', 'var(--sk-navy)', cache, prefix + 'ps');
      setAttr(fl.cloth, 'fill', 'var(--sk-accent)', cache, prefix + 'cf');
      setAttr(fl.cloth, 'stroke', 'var(--sk-navy)', cache, prefix + 'cs');
      setAttr(fl.finial, 'fill', 'var(--sk-navy)', cache, prefix + 'ff');
      setAttr(fl.socket, 'fill', 'var(--sk-navy)', cache, prefix + 'ss');
    }
  }

  // Compute exact threshold value (in m/s²) and active column highlight weights for Step 1
  function evalStep1Threshold(u) {
    const colHi = [0, 0, 0];
    let thrVal = 1;

    if (u < 3.45) {
      thrVal = 1;
      colHi[0] = 1;
    } else if (u < 4.15) {
      const p = easeInOutCubic((u - 3.45) / 0.70);
      thrVal = lerp(1, 2, p);
      colHi[0] = 1 - p;
      colHi[1] = p;
    } else if (u < 4.85) {
      thrVal = 2;
      colHi[1] = 1;
    } else if (u < 5.55) {
      const p = easeInOutCubic((u - 4.85) / 0.70);
      thrVal = lerp(2, 3, p);
      colHi[1] = 1 - p;
      colHi[2] = p;
    } else if (u < 8.95) {
      thrVal = 3;
      colHi[2] = 1;
    } else {
      const p = easeInOutCubic((u - 8.95) / (CYCLE_1 - 8.95));
      thrVal = lerp(3, 1, p);
      colHi[2] = 1 - p;
      colHi[0] = p;
    }

    return { thrVal, colHi };
  }

  // Compute exact threshold value and column highlights for Step 2 (cycles 2 → 3 → 1 → 2)
  function evalStep2Threshold(u) {
    const colHi = [0, 0, 0];
    let thrVal = 2;

    if (u < 2.40) {
      thrVal = 2;
      colHi[1] = 1;
    } else if (u < 3.05) {
      const p = easeInOutCubic((u - 2.40) / 0.65);
      thrVal = lerp(2, 3, p);
      colHi[1] = 1 - p;
      colHi[2] = p;
    } else if (u < 5.45) {
      thrVal = 3;
      colHi[2] = 1;
    } else if (u < 6.20) {
      const p = easeInOutCubic((u - 5.45) / 0.75);
      thrVal = lerp(3, 1, p);
      colHi[2] = 1 - p;
      colHi[0] = p;
    } else if (u < 8.35) {
      thrVal = 1;
      colHi[0] = 1;
    } else {
      const p = easeInOutCubic((u - 8.35) / (CYCLE_2 - 8.35));
      thrVal = lerp(1, 2, p);
      colHi[0] = 1 - p;
      colHi[1] = p;
    }

    return { thrVal, colHi };
  }

  Scene.register(ID, {
    setup(api) {
      state = null;
      if (!api || !api.slide) return;
      if (typeof Signals === 'undefined' || !Array.isArray(Signals.S) || Signals.S.length < 3) {
        return;
      }

      const root = api.slide;
      const q = (id) => root.querySelector('#' + ID + '-' + id);

      const gStems = q('stems');
      const gTrace = q('trace');
      const gArrows = q('turn-arrows');
      const gDots = q('dots');
      const gDrops = q('step-drops');
      const gPosts = q('posts');
      const gTurnFlags = q('turn-flags');
      const gTravel = q('travel-flags');

      const waterLevel = q('water-level');
      const waveBack = q('wave-back');
      const waveFront = q('wave-front');
      const waterCrest = q('water-crest');
      const buoy = q('buoy');
      const sluiceRod = q('sluice-rod');
      const sluiceWheel = q('sluice-wheel');

      const colHiEls = [q('col-hi-1'), q('col-hi-2'), q('col-hi-3')];
      const colFlagGroups = [q('col-flags-1'), q('col-flags-2'), q('col-flags-3')];
      const countEls = [q('count-1'), q('count-2'), q('count-3')];

      if (!gStems || !gTrace || !gArrows || !gDots || !gDrops || !gPosts || !gTurnFlags || !gTravel) {
        return;
      }

      // Reset managed groups so repeated setup() calls never duplicate nodes
      [gStems, gTrace, gArrows, gDots, gDrops, gPosts, gTurnFlags, gTravel].forEach(clearGroup);
      colFlagGroups.forEach(clearGroup);

      // Extend wave paths once so continuous translation never reveals clip edges
      if (waveBack) waveBack.setAttribute('d', buildWavePath(-3, -6, true));
      if (waveFront) waveFront.setAttribute('d', buildWavePath(0, 6, true));
      if (waterCrest) waterCrest.setAttribute('d', buildWavePath(0, 6, false));

      const S = Signals.S.slice();
      const cache = Object.create(null);

      // Derive candidate turns (reversals) and step magnitudes directly from Signals.S
      const turns = [];
      for (let i = 1; i < S.length - 1; i++) {
        const dPrev = S[i] - S[i - 1];
        const dNext = S[i + 1] - S[i];
        if (dPrev * dNext < 0) {
          const leftMag = Math.abs(dPrev);
          const rightMag = Math.abs(dNext);
          const cx = xOf(i);
          const cy = yPlot(S[i]);
          const xPrev = xOf(i - 1);
          const yPrev = yPlot(S[i - 1]);
          const xNext = xOf(i + 1);
          const yNext = yPlot(S[i + 1]);
          const angIn = Math.atan2(cy - yPrev, cx - xPrev) * (180 / Math.PI);
          const angOut = Math.atan2(yNext - cy, xNext - cx) * (180 / Math.PI);
          const shorterSide = leftMag <= rightMag ? -1 : 1;
          const minMag = Math.min(leftMag, rightMag);

          // Seat flag squarely on the shorter post (offset inward on left post so pennant clears right post)
          const flagX = shorterSide < 0 ? (cx - POST_HALF_GAP - POST_W + 10) : (cx + POST_HALF_GAP + POST_W / 2);
          const flagY = yBasin(minMag);

          turns.push({
            idx: turns.length,
            i,
            cx,
            cy,
            xPrev,
            yPrev,
            xNext,
            yNext,
            angIn,
            angOut,
            leftMag,
            rightMag,
            minMag,
            isPeak: dPrev > 0,
            shorterSide,
            flagX,
            flagY,
            dropStart: 1.15 + turns.length * 0.225,
            flagStart: 1.65 + turns.length * 0.225,
            period: 2.0 + turns.length * 0.14,
            phaseOff: turns.length * 0.31,
          });
        }
      }

      // Compute threshold tallies purely from derived turns
      const colAccepted = THRESHOLDS.map((thr) =>
        turns.filter((tr) => tr.leftMag >= thr && tr.rightMag >= thr)
      );
      const counts = colAccepted.map((list) => list.length);

      // Build stems (upper plot)
      const stems = S.map((val, i) => {
        const cx = xOf(i);
        return makeEl('line', {
          x1: cx,
          y1: PLOT_Y0,
          x2: cx,
          y2: PLOT_Y0,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 3.5,
          'stroke-linecap': 'round',
          opacity: '0',
        }, gStems);
      });

      // Build trace segments (upper plot)
      const segments = [];
      for (let i = 0; i < S.length - 1; i++) {
        segments.push({
          x1: xOf(i),
          y1: yPlot(S[i]),
          x2: xOf(i + 1),
          y2: yPlot(S[i + 1]),
          el: makeEl('line', {
            x1: xOf(i),
            y1: yPlot(S[i]),
            x2: xOf(i),
            y2: yPlot(S[i]),
            stroke: 'var(--sk-blue-mid)',
            'stroke-width': 5.5,
            'stroke-linecap': 'round',
            opacity: '0',
          }, gTrace),
        });
      }

      // Build dots + vertex pulse rings (upper plot)
      const turnIndexSet = Object.create(null);
      turns.forEach((tr) => { turnIndexSet[tr.i] = true; });
      const dots = S.map((val, i) => {
        const cx = xOf(i);
        const cy = yPlot(val);
        const isTurn = Boolean(turnIndexSet[i]);
        const g = makeEl('g', { transform: 'translate(' + cx + ' ' + cy + ') scale(0)', opacity: '0' }, gDots);
        const ring = makeEl('circle', {
          cx: 0,
          cy: 0,
          r: isTurn ? 17 : 14,
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 3,
          opacity: '0',
        }, g);
        const dot = makeEl('circle', {
          cx: 0,
          cy: 0,
          r: isTurn ? 9 : 7.5,
          fill: isTurn ? 'var(--sk-blue-mid)' : 'var(--sk-pale)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 4,
        }, g);
        return { g, ring, dot, cx, cy, isTurn };
      });

      // Build directional reversal arrows right along the incoming/outgoing slopes of each turn
      const turnArrows = turns.map((tr) => {
        const g = makeEl('g', { opacity: '0' }, gArrows);
        const inX = lerp(tr.xPrev, tr.cx, 0.72);
        const inY = lerp(tr.yPrev, tr.cy, 0.72);
        const outX = lerp(tr.cx, tr.xNext, 0.28);
        const outY = lerp(tr.cy, tr.yNext, 0.28);

        const inHead = makeEl('path', {
          d: 'M-11 -9 L9 0 L-11 9 L-6 0 Z',
          fill: 'var(--sk-navy)',
          stroke: 'var(--sk-card)',
          'stroke-width': 1.5,
          'stroke-linejoin': 'round',
          transform: 'translate(' + inX.toFixed(1) + ' ' + inY.toFixed(1) + ') rotate(' + tr.angIn.toFixed(1) + ')',
        }, g);

        const outHead = makeEl('path', {
          d: 'M-11 -9 L9 0 L-11 9 L-6 0 Z',
          fill: 'var(--sk-navy)',
          stroke: 'var(--sk-card)',
          'stroke-width': 1.5,
          'stroke-linejoin': 'round',
          transform: 'translate(' + outX.toFixed(1) + ' ' + outY.toFixed(1) + ') rotate(' + tr.angOut.toFixed(1) + ')',
        }, g);

        const glider = makeEl('path', {
          d: 'M-12 -10 L10 0 L-12 10 L-6 0 Z',
          fill: 'var(--sk-blue-deep)',
          stroke: 'var(--sk-card)',
          'stroke-width': 1.8,
          'stroke-linejoin': 'round',
          opacity: '0',
        }, g);

        return { g, inHead, outHead, glider, inX, inY, outX, outY };
      });

      // Build paired magnitude posts + horizontal minimum bridge pin + travelling drop bars
      const postPairs = turns.map((tr) => {
        const leftX = tr.cx - POST_HALF_GAP - POST_W;
        const rightX = tr.cx + POST_HALF_GAP;
        const left = createPostGroup(leftX, tr.leftMag, gPosts);
        const right = createPostGroup(rightX, tr.rightMag, gPosts);
        const bridge = makeEl('line', {
          x1: leftX + POST_W,
          y1: tr.flagY,
          x2: rightX,
          y2: tr.flagY,
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
          'stroke-linecap': 'round',
          opacity: '0',
        }, gPosts);

        // Travelling step-magnitude drops from upper plot directly down into post slots
        const leftPlotY1 = Math.min(tr.yPrev, tr.cy);
        const leftPlotY2 = Math.max(tr.yPrev, tr.cy);
        const rightPlotY1 = Math.min(tr.cy, tr.yNext);
        const rightPlotY2 = Math.max(tr.cy, tr.yNext);

        const leftDrop = makeEl('rect', {
          x: leftX,
          y: leftPlotY1,
          width: 14,
          height: leftPlotY2 - leftPlotY1,
          rx: 3,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
          'stroke-linejoin': 'round',
          opacity: '0',
        }, gDrops);

        const rightDrop = makeEl('rect', {
          x: rightX,
          y: rightPlotY1,
          width: 14,
          height: rightPlotY2 - rightPlotY1,
          rx: 3,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
          'stroke-linejoin': 'round',
          opacity: '0',
        }, gDrops);

        return {
          left,
          right,
          bridge,
          leftDrop: { el: leftDrop, yPlotTop: leftPlotY1, hPlot: leftPlotY2 - leftPlotY1, xDest: leftX, yDest: left.yTop, hDest: left.h },
          rightDrop: { el: rightDrop, yPlotTop: rightPlotY1, hPlot: rightPlotY2 - rightPlotY1, xDest: rightX, yDest: right.yTop, hDest: right.h },
        };
      });

      // Build flags standing on the limiting shorter post of each turn
      const turnFlags = turns.map((tr) => createTurnFlag(tr.flagX, tr.flagY, gTurnFlags));

      // Build landed flags inside each result column (scaled 0.78 on sockets -74, -42, -10)
      const colFlags = colAccepted.map((accepted, colIdx) => {
        const group = colFlagGroups[colIdx];
        return accepted.map((tr, sockIdx) => {
          const sx = SOCKET_DX[sockIdx];
          const el = makeEl('use', {
            href: '#' + ID + '-flag-icon',
            transform: 'translate(' + sx + ' 0) scale(' + FLAG_COL_SCALE + ')',
            opacity: '0',
          }, group);
          return { el, sx, colIdx, sockIdx, turnIdx: tr.idx };
        });
      });

      // Build travelling flags flying from accepted turns (at threshold 1) into column 1
      const travelFlights = [];
      colAccepted[0].forEach((tr, sockIdx) => {
        const el = makeEl('use', {
          href: '#' + ID + '-flag-icon',
          opacity: '0',
        }, gTravel);
        travelFlights.push({
          el,
          turnIdx: tr.idx,
          colIdx: 0,
          sockIdx,
          startX: tr.flagX,
          startY: tr.flagY,
          endX: COL_X[0] + SOCKET_DX[sockIdx],
          endY: COL_Y,
          launch: 2.25 + sockIdx * 0.25,
          dur: 0.62,
        });
      });

      // Initialize count labels to dash until tallied
      countEls.forEach((el, idx) => {
        if (el) setText(el, '–', cache, 'cnt' + idx);
      });

      state = {
        S,
        turns,
        counts,
        colAccepted,
        stems,
        segments,
        dots,
        turnArrows,
        postPairs,
        turnFlags,
        colFlags,
        travelFlights,
        waterLevel,
        waveBack,
        waveFront,
        waterCrest,
        buoy,
        sluiceRod,
        sluiceWheel,
        colHiEls,
        countEls,
        cache,
        step: 1,
        stepStart: 0,
        lastT: 0,
        hasDrawn: false,
        lastThrVal: 1,
        lastColHi: [1, 0, 0],
        lastDataReveal: 0,
        transActive: false,
        transStart: 0,
        transDur: 0.65,
        transFromThr: 1,
        transFromColHi: [1, 0, 0],
        transFromReveal: 0,
        countsLocked: false,
        selectedThreshold: null,
        thresholdControls: THRESHOLDS.map(threshold => q('col-' + threshold)),
      };
      selectionEvents?.abort();
      selectionEvents = new AbortController();
      const options = { signal: selectionEvents.signal };
      state.thresholdControls.forEach((control, i) => {
        const select = () => {
          if (state.step !== 2) return;
          state.selectedThreshold = THRESHOLDS[i];
          state.transActive = true;
          state.transStart = state.lastT;
          state.transDur = 0.65;
          state.transFromThr = state.lastThrVal;
          state.transFromColHi = state.lastColHi.slice();
          state.transFromReveal = state.lastDataReveal;
          state.thresholdControls.forEach((node, j) => node.setAttribute('aria-pressed', String(i === j)));
        };
        control.addEventListener('click', select, options);
        control.addEventListener('keydown', event => {
          if (event.key !== 'Enter' && event.key !== ' ') return;
          event.preventDefault();
          event.stopPropagation();
          select();
        }, options);
      });
    },

    step(n, api) {
      if (!state) return;
      const target = clamp(Math.floor(n) || 1, 1, 2);
      const tNow = api && typeof api.stepStarted === 'number' ? api.stepStarted : state.lastT;

      if (state.hasDrawn && target !== state.step) {
        state.transActive = true;
        state.transStart = tNow;
        state.transDur = target === 2 ? 0.65 : 0.60;
        state.transFromThr = state.lastThrVal;
        state.transFromColHi = state.lastColHi.slice();
        state.transFromReveal = state.lastDataReveal;
        if (target === 2) {
          state.countsLocked = true;
        }
      } else if (!state.hasDrawn && target === 2) {
        // Direct jump to Step 2 renders finished tally and threshold 2 immediately
        state.transActive = false;
        state.countsLocked = true;
      }

      state.selectedThreshold = null;
      state.thresholdControls.forEach((control, i) => {
        control.setAttribute('tabindex', target === 2 ? '0' : '-1');
        control.style.cursor = target === 2 ? 'pointer' : '';
        if (target === 2) {
          control.setAttribute('role', 'button');
          control.setAttribute('aria-label', 'Threshold ' + THRESHOLDS[i] + ' m/s²');
          control.setAttribute('aria-pressed', 'false');
        } else {
          control.removeAttribute('role');
          control.removeAttribute('aria-label');
          control.removeAttribute('aria-pressed');
        }
      });
      state.step = target;
      state.stepStart = tNow;
    },

    draw(api, t) {
      if (!state) return;
      const st = state;
      const cache = st.cache;
      const time = Math.max(0, t || 0);
      st.lastT = time;

      const stepStart = api && typeof api.stepStarted === 'number' ? api.stepStarted : st.stepStart;
      const localT = Math.max(0, time - stepStart);

      // 1. Continuous ambient water waves and buoy rhythm (runs identically on all steps)
      const waveFrontDx = -(((time * 34) % 180 + 180) % 180);
      const waveBackDx = (((time * 20) % 180 + 180) % 180) - 180;
      const waveBobY = Math.sin(time * 2.15) * 1.1;
      if (st.waveBack) {
        setAttr(st.waveBack, 'transform', 'translate(' + waveBackDx.toFixed(1) + ' ' + (-waveBobY * 0.7).toFixed(1) + ')', cache, 'wb');
      }
      if (st.waveFront) {
        setAttr(st.waveFront, 'transform', 'translate(' + waveFrontDx.toFixed(1) + ' ' + waveBobY.toFixed(1) + ')', cache, 'wf');
      }
      if (st.waterCrest) {
        setAttr(st.waterCrest, 'transform', 'translate(' + waveFrontDx.toFixed(1) + ' ' + waveBobY.toFixed(1) + ')', cache, 'wc');
      }
      if (st.buoy) {
        const buoyDy = Math.sin(time * 2.1 + 0.6) * 2.0;
        const buoyRot = Math.sin(time * 1.65) * 3.5;
        setAttr(st.buoy, 'transform', 'translate(214 ' + buoyDy.toFixed(1) + ') rotate(' + buoyRot.toFixed(1) + ')', cache, 'buoy');
      }

      // 2. Step-specific choreography parameters
      const isStep2 = st.step === 2;
      const cycle = isStep2 ? Math.floor(localT / CYCLE_2) : Math.floor(localT / CYCLE_1);
      const u = isStep2 ? (localT % CYCLE_2) : (localT % CYCLE_1);

      const thInfo = isStep2 ? evalStep2Threshold(u) : evalStep1Threshold(u);
      let thrVal = thInfo.thrVal;
      let colHi = thInfo.colHi;
      if (st.selectedThreshold !== null) {
        thrVal = st.selectedThreshold;
        colHi = THRESHOLDS.map(threshold => Number(threshold === thrVal));
      }
      let dataReveal = 1;

      if (st.transActive) {
        const bt = (time - st.transStart) / st.transDur;
        if (bt >= 1) {
          st.transActive = false;
        } else {
          const be = easeInOutCubic(bt);
          thrVal = lerp(st.transFromThr, thrVal, be);
          colHi = [
            lerp(st.transFromColHi[0], colHi[0], be),
            lerp(st.transFromColHi[1], colHi[1], be),
            lerp(st.transFromColHi[2], colHi[2], be),
          ];
          dataReveal = lerp(st.transFromReveal, 1, clamp(bt * 1.7, 0, 1));
        }
      }

      st.lastThrVal = thrVal;
      st.lastColHi = colHi.slice();
      st.lastDataReveal = dataReveal;

      const waterY = yBasin(thrVal);
      if (st.waterLevel) {
        setAttr(st.waterLevel, 'transform', 'translate(0 ' + waterY.toFixed(1) + ')', cache, 'wl');
      }
      if (st.sluiceRod) {
        setAttr(st.sluiceRod, 'y2', waterY.toFixed(1), cache, 'srod');
      }
      if (st.sluiceWheel) {
        const wheelDeg = (thrVal - 1) * 120;
        setAttr(st.sluiceWheel, 'transform', 'translate(1096 488) rotate(' + wheelDeg.toFixed(1) + ')', cache, 'swh');
      }

      // 3. Column highlights
      for (let k = 0; k < 3; k++) {
        if (st.colHiEls[k]) {
          setAttr(st.colHiEls[k], 'opacity', clamp(colHi[k], 0, 1).toFixed(2), cache, 'chi' + k);
        }
      }

      // 4. Signal S stems, trace segments, and sample dots (visible within 0.5 s!)
      const firstRun = !isStep2 && cycle === 0 && !st.countsLocked;
      for (let i = 0; i < st.S.length; i++) {
        let stemP = 1;
        let dotScale = 1;
        let dotOp = 1;
        let ringOp = 0;
        let ringScale = 1;

        if (firstRun) {
          const sStart = i * 0.22;
          stemP = easeOutCubic((u - sStart) / 0.20);
          dotScale = easeOutBack((u - sStart - 0.04) / 0.20);
          dotOp = clamp((u - sStart) / 0.08, 0, 1);
        } else if (!isStep2 && u < 1.30) {
          // Gentle replay beat-scan pulse across samples 1..5 without erasing the curve
          const beatCenter = i * 0.22 + 0.12;
          const dist = Math.abs(u - beatCenter);
          if (dist < 0.24) {
            const k = 1 - dist / 0.24;
            ringOp = k * 0.75;
            ringScale = 1 + (1 - k) * 0.38;
          }
        }

        const curY = lerp(PLOT_Y0, yPlot(st.S[i]), stemP);
        setAttr(st.stems[i], 'y2', curY.toFixed(1), cache, 'sy' + i);
        setAttr(st.stems[i], 'opacity', (firstRun ? clamp((u - i * 0.22) / 0.08, 0, 1) : 1).toFixed(2), cache, 'so' + i);

        const d = st.dots[i];
        setAttr(d.g, 'transform', 'translate(' + d.cx + ' ' + d.cy + ') scale(' + Math.max(0, dotScale).toFixed(2) + ')', cache, 'dg' + i);
        setAttr(d.g, 'opacity', dotOp.toFixed(2), cache, 'do' + i);

        // Pulse ring on turn vertex when gliding reversal arrow crosses it
        if (d.isTurn) {
          for (let ti = 0; ti < st.turns.length; ti++) {
            const tr = st.turns[ti];
            if (tr.i === i) {
              const ph = (((time / tr.period) + tr.phaseOff) % 1 + 1) % 1;
              const dCross = Math.abs(ph - 0.5);
              if (dCross < 0.14) {
                const kp = 1 - dCross / 0.14;
                const turnPulse = (isStep2 ? 0.85 : 0.48) * kp;
                if (turnPulse > ringOp) {
                  ringOp = turnPulse;
                  ringScale = 0.92 + (1 - kp) * 0.48;
                }
              }
              break;
            }
          }
        }

        setAttr(d.ring, 'opacity', ringOp.toFixed(2), cache, 'ro' + i);
        setAttr(d.ring, 'transform', 'scale(' + ringScale.toFixed(2) + ')', cache, 'rs' + i);
      }

      for (let i = 0; i < st.segments.length; i++) {
        const seg = st.segments[i];
        let segP = 1;
        if (firstRun) {
          segP = easeOutCubic((u - (i + 1) * 0.22 + 0.08) / 0.20);
        }
        const ex = lerp(seg.x1, seg.x2, segP);
        const ey = lerp(seg.y1, seg.y2, segP);
        setAttr(seg.el, 'x2', ex.toFixed(1), cache, 'tx' + i);
        setAttr(seg.el, 'y2', ey.toFixed(1), cache, 'ty' + i);
        setAttr(seg.el, 'opacity', (segP > 0.01 ? 1 : 0).toFixed(2), cache, 'to' + i);
      }

      // 5. Turn reversal arrows (continuously reversing in BOTH steps, emphasized in Step 2!)
      const arrowBaseOp = firstRun ? easeOutCubic((u - 0.92) / 0.35) : 1;
      const headScale = isStep2 ? 1.15 : 0.96;
      const gliderScale = isStep2 ? 1.24 : 1.02;

      for (let ti = 0; ti < st.turns.length; ti++) {
        const tr = st.turns[ti];
        const arr = st.turnArrows[ti];
        setAttr(arr.g, 'opacity', arrowBaseOp.toFixed(2), cache, 'ao' + ti);

        const beat = Math.sin(time * (2 * Math.PI / tr.period) + tr.phaseOff * 6.283);
        const hs = headScale + (isStep2 ? 0.07 * Math.max(0, beat) : 0);
        setAttr(arr.inHead, 'transform', 'translate(' + arr.inX.toFixed(1) + ' ' + arr.inY.toFixed(1) + ') rotate(' + tr.angIn.toFixed(1) + ') scale(' + hs.toFixed(2) + ')', cache, 'aih' + ti);
        setAttr(arr.outHead, 'transform', 'translate(' + arr.outX.toFixed(1) + ' ' + arr.outY.toFixed(1) + ') rotate(' + tr.angOut.toFixed(1) + ') scale(' + hs.toFixed(2) + ')', cache, 'aoh' + ti);

        // Gliding arrow enters along incoming half, pivots across vertex, exits along outgoing half
        const ph = (((time / tr.period) + tr.phaseOff) % 1 + 1) % 1;
        let gx, gy, ga;
        if (ph < 0.45) {
          const s = lerp(0.50, 0.92, ph / 0.45);
          gx = lerp(tr.xPrev, tr.cx, s);
          gy = lerp(tr.yPrev, tr.cy, s);
          ga = tr.angIn;
        } else if (ph < 0.55) {
          const pTurn = easeInOutCubic((ph - 0.45) / 0.10);
          gx = tr.cx;
          gy = tr.cy;
          ga = lerp(tr.angIn, tr.angOut, pTurn);
        } else {
          const s = lerp(0.08, 0.50, (ph - 0.55) / 0.45);
          gx = lerp(tr.cx, tr.xNext, s);
          gy = lerp(tr.cy, tr.yNext, s);
          ga = tr.angOut;
        }
        const gFade = Math.min(clamp(ph / 0.12, 0, 1), clamp((1 - ph) / 0.12, 0, 1));
        setAttr(arr.glider, 'transform', 'translate(' + gx.toFixed(1) + ' ' + gy.toFixed(1) + ') rotate(' + ga.toFixed(1) + ') scale(' + gliderScale.toFixed(2) + ')', cache, 'agl' + ti);
        setAttr(arr.glider, 'opacity', (arrowBaseOp * gFade * (isStep2 ? 1 : 0.88)).toFixed(2), cache, 'ago' + ti);
      }

      // 6. Step-magnitude drops and paired posts in the tide basin
      for (let ti = 0; ti < st.turns.length; ti++) {
        const tr = st.turns[ti];
        const pair = st.postPairs[ti];
        const dropP = firstRun ? clamp((u - tr.dropStart) / 0.50, 0, 1) : (isStep2 ? 1 : clamp((u - tr.dropStart) / 0.50, 0, 1));
        const showEchoDrop = !isStep2 && !firstRun && u >= tr.dropStart && u <= tr.dropStart + 0.50;

        const drops = [pair.leftDrop, pair.rightDrop];
        for (let di = 0; di < 2; di++) {
          const dr = drops[di];
          const shouldDrawDrop = (firstRun && dropP > 0 && dropP < 1) || showEchoDrop;
          if (shouldDrawDrop) {
            const pNorm = firstRun ? dropP : clamp((u - tr.dropStart) / 0.50, 0, 1);
            let dw, dx, dy, dh, dop;
            if (pNorm < 0.20) {
              const kp = pNorm / 0.20;
              dw = 14;
              dx = dr.xDest + (POST_W - dw) / 2;
              dy = dr.yPlotTop;
              dh = dr.hPlot;
              dop = easeOutCubic(kp) * (firstRun ? 1 : 0.72);
            } else {
              const ke = easeInOutCubic((pNorm - 0.20) / 0.80);
              dw = lerp(14, POST_W, ke);
              dx = dr.xDest + (POST_W - dw) / 2;
              dy = lerp(dr.yPlotTop, dr.yDest, ke);
              dh = lerp(dr.hPlot, dr.hDest, ke);
              dop = firstRun ? 1 : 0.72 * (1 - 0.35 * ke);
            }
            setAttr(dr.el, 'x', dx.toFixed(1), cache, 'drx' + ti + '_' + di);
            setAttr(dr.el, 'y', dy.toFixed(1), cache, 'dry' + ti + '_' + di);
            setAttr(dr.el, 'width', dw.toFixed(1), cache, 'drw' + ti + '_' + di);
            setAttr(dr.el, 'height', Math.max(1, dh).toFixed(1), cache, 'drh' + ti + '_' + di);
            setAttr(dr.el, 'opacity', dop.toFixed(2), cache, 'dro' + ti + '_' + di);
          } else {
            setAttr(dr.el, 'opacity', '0', cache, 'dro' + ti + '_' + di);
          }
        }

        const postVis = (firstRun ? (dropP >= 1 ? 1 : 0) : 1) * dataReveal;
        const postList = [pair.left, pair.right];
        for (let pi = 0; pi < 2; pi++) {
          const post = postList[pi];
          const subMix = clamp((post.yTop - waterY) / 16, 0, 1);
          const muted = subMix >= 0.45;
          stylePost(post, muted, cache, 'p' + ti + '_' + pi);
          setAttr(post.g, 'opacity', (postVis * lerp(1, 0.68, subMix)).toFixed(2), cache, 'po' + ti + '_' + pi);

          // Inspection highlight pulse on failing posts during Step 1 threshold 2 and 3 checks
          let pPulse = 0;
          if (!isStep2 && !st.transActive) {
            if (u >= 4.18 && u <= 4.78 && post.mag < 2) {
              const pStart = 4.18 + ti * 0.16;
              if (u >= pStart && u <= pStart + 0.28) {
                pPulse = Math.sin(Math.PI * (u - pStart) / 0.28);
              }
            } else if (u >= 5.58 && u <= 6.18 && post.mag < 3) {
              const pStart = 5.58 + ti * 0.16;
              if (u >= pStart && u <= pStart + 0.28) {
                pPulse = Math.sin(Math.PI * (u - pStart) / 0.28);
              }
            }
          }
          setAttr(post.pulse, 'opacity', (pPulse * 0.92).toFixed(2), cache, 'pp' + ti + '_' + pi);
        }

        setAttr(pair.bridge, 'opacity', (postVis * (waterY > tr.flagY + 12 ? 0.95 : 0.45)).toFixed(2), cache, 'br' + ti);

        // Turn flag mounted on the shorter post (stands dry at rail 1, drowns smoothly above 1)
        const fl = st.turnFlags[ti];
        const flagRise = firstRun ? easeOutBack((u - tr.flagStart) / 0.26) : (isStep2 ? 1 : 1);
        const flagOpBase = firstRun ? clamp((u - tr.flagStart) / 0.08, 0, 1) : dataReveal;
        const dry = clamp((waterY - (tr.flagY - 26)) / 24, 0, 1);
        const drowned = dry < 0.5;
        styleTurnFlag(fl, drowned, cache, 'tf' + ti);

        const droop = (1 - dry) * tr.shorterSide * 26;
        const flutter = dry * (0.93 + 0.07 * Math.sin(time * 5.2 + ti * 1.9));
        const sy = Math.max(0.01, flagRise);
        const sx = sy * flutter;
        const flagAlpha = flagOpBase * lerp(0.38, 1.0, dry);

        setAttr(fl.outer, 'transform', 'translate(' + tr.flagX + ' ' + tr.flagY + ')', cache, 'tfo' + ti);
        setAttr(fl.outer, 'opacity', flagAlpha.toFixed(2), cache, 'tfa' + ti);
        setAttr(fl.swing, 'transform', 'rotate(' + droop.toFixed(1) + ') scale(' + sx.toFixed(2) + ' ' + sy.toFixed(2) + ')', cache, 'tfs' + ti);
      }

      // 7. Travelling flags from accepted turns into Column 1 sockets
      const arrivedCount = [0, 0, 0];
      const landPop = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
      const runTravel = !isStep2 && !st.transActive;

      for (let fi = 0; fi < st.travelFlights.length; fi++) {
        const fl = st.travelFlights[fi];
        if (!runTravel) {
          setAttr(fl.el, 'opacity', '0', cache, 'trfo' + fi);
          arrivedCount[fl.colIdx]++;
          continue;
        }

        const p = (u - fl.launch) / fl.dur;
        if (p <= 0 || p >= 1) {
          setAttr(fl.el, 'opacity', '0', cache, 'trfo' + fi);
          if (p >= 1) {
            arrivedCount[fl.colIdx]++;
            const age = u - (fl.launch + fl.dur);
            if (age >= 0 && age < 0.28) {
              landPop[fl.colIdx][fl.sockIdx] = Math.sin(Math.PI * age / 0.28) * 0.20;
            }
          }
        } else {
          const e = easeInOutCubic(p);
          const x = lerp(fl.startX, fl.endX, e);
          const y = lerp(fl.startY, fl.endY, e) - 68 * Math.sin(Math.PI * p);
          const sc = lerp(FLAG_TURN_SCALE, FLAG_COL_SCALE, e);
          const rot = Math.sin(Math.PI * p) * 10;
          const op = Math.min(clamp(p / 0.08, 0, 1), clamp((1 - p) / 0.06, 0, 1));
          setAttr(fl.el, 'transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ') rotate(' + rot.toFixed(1) + ') scale(' + sc.toFixed(2) + ')', cache, 'trft' + fi);
          setAttr(fl.el, 'opacity', op.toFixed(2), cache, 'trfo' + fi);
        }
      }

      // 8. Column landed flags
      const drainResetFade = (!isStep2 && !st.transActive && u >= 8.95)
        ? lerp(1, 0.22, easeInOutCubic((u - 8.95) / (CYCLE_1 - 8.95)))
        : 1;

      for (let colIdx = 0; colIdx < st.colFlags.length; colIdx++) {
        const list = st.colFlags[colIdx];
        for (let si = 0; si < list.length; si++) {
          const cf = list[si];
          let op = 0;
          if (isStep2 || st.countsLocked) {
            op = 1;
          } else if (cycle === 0) {
            op = si < arrivedCount[colIdx] ? 1 : 0;
            if (u >= 8.95 && si < arrivedCount[colIdx]) op = drainResetFade;
          } else {
            // Subsequent Step 1 cycles dim sockets faintly before each flag re-lands
            op = (u < 8.95 && si < arrivedCount[colIdx]) ? 1 : (u >= 8.95 ? drainResetFade : 0.22);
          }
          const pop = landPop[colIdx][si];
          const sc = FLAG_COL_SCALE * (1 + pop);
          setAttr(cf.el, 'transform', 'translate(' + cf.sx + ' 0) scale(' + sc.toFixed(2) + ')', cache, 'cft' + colIdx + '_' + si);
          setAttr(cf.el, 'opacity', op.toFixed(2), cache, 'cfo' + colIdx + '_' + si);
        }
      }

      // 9. Numeric result counts (stay "–" until tallied in Cycle 0; stay visible once revealed)
      if (st.countsLocked || isStep2 || cycle >= 1) {
        for (let k = 0; k < 3; k++) {
          if (st.countEls[k]) setText(st.countEls[k], String(st.counts[k]), cache, 'cnt' + k);
        }
        if (cycle >= 1) st.countsLocked = true;
      } else {
        if (st.countEls[0]) {
          setText(st.countEls[0], arrivedCount[0] > 0 ? String(arrivedCount[0]) : '–', cache, 'cnt0');
        }
        if (st.countEls[1]) {
          setText(st.countEls[1], u >= 4.68 ? String(st.counts[1]) : '–', cache, 'cnt1');
        }
        if (st.countEls[2]) {
          setText(st.countEls[2], u >= 6.10 ? String(st.counts[2]) : '–', cache, 'cnt2');
        }
      }

      st.hasDrawn = true;
    },

    dispose() {
      selectionEvents?.abort();
      state = null;
    },
  });
})();

Scene.register('recipe-signal', (function () {
  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Plot geometry matching scene.svg.js exactly
  const X0 = 246;
  const X_SCALE = 188; // px per s (0..8 s -> 246..1750)
  const Y0 = 742;
  const Y_SCALE = 52;  // px per m/s^2 (0..7 m/s^2 -> 742..378)

  const T_START = 0;
  const T_END = 8;
  const Y_START = 2;
  const Y_HOLD = 6;
  const RAMP_FAST = 2;
  const RAMP_SLOW = 4;
  const HOLD_START = 4;
  const HOLD_END = 6;

  // Rail vertical offsets so both parallel traces and cabins sit cleanly on the floor beam
  const FAST_OFFSET = -4; // fast trace at y = 426 on hold beam (cabin hub cy = -4)
  const SLOW_OFFSET = 4;  // slow trace at y = 434 on hold beam (cabin hub cy = +4)

  // Plaque mechanical stem entry coordinates
  const PLAQUE_FAST_X = 1574;
  const PLAQUE_SLOW_X = 1714;
  const PLAQUE_STEM_TOP = 385; // inside the plaque stems

  // Slope label visual center pivots for clean scale pops
  const FAST_SLOPE_CX = 540;
  const FAST_SLOPE_CY = 607;
  const SLOW_SLOPE_CX = 810;
  const SLOW_SLOPE_CY = 576;
  const FAST_MEAN_CX = 1574;
  const FAST_MEAN_CY = 325;
  const SLOW_MEAN_CX = 1714;
  const SLOW_MEAN_CY = 325;

  // Timing constants (cycles 6-10 s, finished hold >= 2.5 s)
  const S1_CYCLE = 8.8;
  const S1_SWEEP = 3.6;
  const S1_FADE = 8.4;

  const S2_CYCLE = 9.0;
  const S2_SWEEP = 4.8;
  const S2_FADE = 8.6;

  const S3_CYCLE = 9.0;
  const S3_SWEEP = 4.8;
  const S3_FADE = 8.6;

  const TOKEN_TRAVEL = 0.85;
  const BAR_TRAVEL = 0.66;

  // Exact sampled data arrays (10 Hz -> 81 samples for 0..8 s)
  const FS = 10;
  let timeArr = [];
  let fastArr = [];
  let slowArr = [];
  let holdTimes = [];
  let holdFastIdx = [];
  let holdSlowIdx = [];

  let fastStats = { rise: 0, run: 0, slope: null };
  let slowStats = { rise: 0, run: 0, slope: null };
  let meanFastFull = null;
  let meanSlowFull = null;

  // State
  let currentStep = 1;
  let prevStep = null;
  let stepStartedLocal = 0;

  // DOM refs and attribute cache
  let refs = null;
  let cache = new WeakMap();

  function mapX(t) {
    return X0 + t * X_SCALE;
  }

  function mapY(a) {
    return Y0 - a * Y_SCALE;
  }

  function evalFast(t) {
    const tc = clamp(t, T_START, T_END);
    if (tc <= RAMP_FAST) {
      return Y_START + (Y_HOLD - Y_START) * (tc / RAMP_FAST);
    }
    return Y_HOLD;
  }

  function evalSlow(t) {
    const tc = clamp(t, T_START, T_END);
    if (tc <= RAMP_SLOW) {
      return Y_START + (Y_HOLD - Y_START) * (tc / RAMP_SLOW);
    }
    return Y_HOLD;
  }

  function traceYFast(t) {
    const tc = clamp(t, T_START, T_END);
    return mapY(evalFast(tc));
  }

  function traceYSlow(t) {
    const tc = clamp(t, T_START, T_END);
    return mapY(evalSlow(tc));
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function lerp(a, b, p) {
    return a + (b - a) * p;
  }

  function smoothstep(edge0, edge1, x) {
    const u = clamp((x - edge0) / (edge1 - edge0), 0, 1);
    return u * u * (3 - 2 * u);
  }

  function easeInOut(p) {
    const u = clamp(p, 0, 1);
    return u < 0.5 ? 2 * u * u : 1 - Math.pow(-2 * u + 2, 2) / 2;
  }

  function formatNum(v) {
    if (v === null || !Number.isFinite(v)) return '–';
    const r = Math.round(v);
    if (Math.abs(v - r) < 1e-6) return String(r);
    return v.toFixed(1);
  }

  function setAttr(el, name, val) {
    if (!el) return;
    const s = String(val);
    let m = cache.get(el);
    if (!m) {
      m = {};
      cache.set(el, m);
    }
    if (m[name] !== s) {
      m[name] = s;
      el.setAttribute(name, s);
    }
  }

  function setText(el, str) {
    if (!el) return;
    const s = String(str);
    let m = cache.get(el);
    if (!m) {
      m = {};
      cache.set(el, m);
    }
    if (m.__text !== s) {
      m.__text = s;
      el.textContent = s;
    }
  }

  function setSlopeDisplay(nodeRef, valueStr, unitStr) {
    if (!nodeRef || !nodeRef.numNode || !nodeRef.unitSpan) return;
    let m = cache.get(nodeRef.el);
    if (!m) {
      m = {};
      cache.set(nodeRef.el, m);
    }
    if (m.__num !== valueStr) {
      m.__num = valueStr;
      nodeRef.numNode.nodeValue = valueStr;
    }
    if (m.__unit !== unitStr) {
      m.__unit = unitStr;
      nodeRef.unitSpan.textContent = unitStr;
    }
  }

  function makeEl(tag, attrs) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        el.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    return el;
  }

  function clearGroup(g) {
    if (!g) return;
    while (g.firstChild) g.removeChild(g.firstChild);
  }

  function buildDataArrays() {
    timeArr = [];
    fastArr = [];
    slowArr = [];
    const totalSamples = T_END * FS;
    for (let i = 0; i <= totalSamples; i++) {
      const t = i / FS;
      timeArr.push(t);
      fastArr.push(evalFast(t));
      slowArr.push(evalSlow(t));
    }

    holdTimes = [];
    holdFastIdx = [];
    holdSlowIdx = [];
    for (let t = HOLD_START; t <= HOLD_END + 1e-6; t += 0.5) {
      const rt = Math.round(t * 2) / 2;
      const idx = Math.round(rt * FS);
      holdTimes.push(rt);
      holdFastIdx.push(idx);
      holdSlowIdx.push(idx);
    }

    fastStats = computeSlope(fastArr, 0, RAMP_FAST);
    slowStats = computeSlope(slowArr, 0, RAMP_SLOW);
    meanFastFull = computeHoldMean(fastArr, T_END);
    meanSlowFull = computeHoldMean(slowArr, T_END);
  }

  function computeSlope(arr, tStart, tEnd) {
    const i0 = Math.round(tStart * FS);
    const i1 = Math.round(tEnd * FS);
    const rise = arr[i1] - arr[i0];
    const run = timeArr[i1] - timeArr[i0];
    return {
      rise: rise,
      run: run,
      slope: run > 0 ? rise / run : null,
    };
  }

  function computeHoldMean(arr, tMax) {
    let sum = 0;
    let count = 0;
    for (let i = 0; i < timeArr.length; i++) {
      if (timeArr[i] >= HOLD_START - 1e-6 && timeArr[i] <= Math.min(tMax, HOLD_END) + 1e-6) {
        sum += arr[i];
        count++;
      }
    }
    return count > 0 ? sum / count : null;
  }

  function populateGrid(g) {
    clearGroup(g);
    // Horizontal guides at 2, 4, 6 m/s^2 (0 is the x-axis line)
    const hVals = [2, 4, 6];
    for (let i = 0; i < hVals.length; i++) {
      const y = mapY(hVals[i]).toFixed(1);
      g.appendChild(makeEl('line', {
        x1: X0,
        y1: y,
        x2: mapX(T_END),
        y2: y,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 1.5,
        'stroke-dasharray': '7 9',
        opacity: 0.55,
      }));
    }
    // Vertical guides at 2 s and 6 s (4 s and 8 s already carry structural stanchions)
    const vTimes = [2, 6];
    for (let i = 0; i < vTimes.length; i++) {
      const x = mapX(vTimes[i]).toFixed(1);
      g.appendChild(makeEl('line', {
        x1: x,
        y1: mapY(7).toFixed(1),
        x2: x,
        y2: Y0,
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 1.5,
        'stroke-dasharray': '6 9',
        opacity: 0.5,
      }));
    }
  }

  function populateBeamRivets(g) {
    clearGroup(g);
    // Subtle stiffeners on beam web and flange rivets matching flat textbook steelwork
    for (let x = 1020; x <= 1740; x += 48) {
      if (x > 1020 && x < 1740) {
        g.appendChild(makeEl('line', {
          x1: x,
          y1: 425,
          x2: x,
          y2: 435,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 1.6,
        }));
      }
      g.appendChild(makeEl('circle', {
        cx: x,
        cy: 422.5,
        r: 1.15,
        fill: 'var(--sk-blue-line)',
      }));
      g.appendChild(makeEl('circle', {
        cx: x,
        cy: 437.5,
        r: 1.15,
        fill: 'var(--sk-blue-line)',
      }));
    }
  }

  function populateAxisTicks(g) {
    clearGroup(g);
    // Y-axis ticks: 0, 2, 4, 6 (few ticks, >= 40 px labels, generous air)
    const yTicks = [0, 2, 4, 6];
    for (let i = 0; i < yTicks.length; i++) {
      const val = yTicks[i];
      const y = mapY(val);
      g.appendChild(makeEl('line', {
        x1: X0 - 12,
        y1: y,
        x2: X0,
        y2: y,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }));
      const txt = makeEl('text', {
        x: X0 - 34,
        y: y + 14,
        'text-anchor': 'end',
        'font-family': 'inherit',
        'font-weight': '650',
        'font-size': 42,
        fill: 'var(--sk-navy)',
      });
      txt.textContent = String(val);
      g.appendChild(txt);
    }

    // X-axis ticks: 0, 2, 4, 6, 8 (5 ticks, clean rhythm)
    const xTicks = [0, 2, 4, 6, 8];
    for (let i = 0; i < xTicks.length; i++) {
      const tVal = xTicks[i];
      const x = mapX(tVal);
      g.appendChild(makeEl('line', {
        x1: x,
        y1: Y0,
        x2: x,
        y2: Y0 + 12,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }));
      const txt = makeEl('text', {
        x: x,
        y: Y0 + 52,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-weight': '650',
        'font-size': 42,
        fill: 'var(--sk-navy)',
      });
      txt.textContent = String(tVal);
      g.appendChild(txt);
    }
  }

  function populateHoldDots(g) {
    clearGroup(g);
    const fastDots = [];
    const slowDots = [];
    for (let i = 0; i < holdTimes.length; i++) {
      const ht = holdTimes[i];
      const x = mapX(ht).toFixed(1);
      const df = makeEl('circle', {
        cx: x,
        cy: (mapY(fastArr[holdFastIdx[i]]) + FAST_OFFSET).toFixed(1),
        r: 2.8,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': 1.9,
        opacity: 0,
      });
      const ds = makeEl('circle', {
        cx: x,
        cy: (mapY(slowArr[holdSlowIdx[i]]) + SLOW_OFFSET).toFixed(1),
        r: 2.8,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 1.9,
        opacity: 0,
      });
      g.appendChild(df);
      g.appendChild(ds);
      fastDots.push(df);
      slowDots.push(ds);
    }
    return { fastDots, slowDots };
  }

  function populateFlyTokens(g) {
    clearGroup(g);
    const holdFastTokens = [];
    const holdSlowTokens = [];

    for (let i = 0; i < holdTimes.length; i++) {
      const tf = makeEl('circle', {
        cx: mapX(holdTimes[i]).toFixed(1),
        cy: mapY(Y_HOLD) + FAST_OFFSET,
        r: 3.4,
        fill: 'var(--sk-blue-mid)',
        opacity: 0,
      });
      const ts = makeEl('circle', {
        cx: mapX(holdTimes[i]).toFixed(1),
        cy: mapY(Y_HOLD) + SLOW_OFFSET,
        r: 3.4,
        fill: 'var(--sk-navy)',
        opacity: 0,
      });
      g.appendChild(tf);
      g.appendChild(ts);
      holdFastTokens.push(tf);
      holdSlowTokens.push(ts);
    }

    // Traveling slope length bars (rise and run travel from geometry into slope results)
    const fastRiseBar = makeEl('rect', {
      x: 617,
      y: 430,
      width: 10,
      height: 208,
      rx: 5,
      fill: 'var(--sk-accent)',
      opacity: 0,
    });
    const fastRunBar = makeEl('rect', {
      x: 246,
      y: 669,
      width: 376,
      height: 10,
      rx: 5,
      fill: 'var(--sk-accent)',
      opacity: 0,
    });
    const slowRiseBar = makeEl('rect', {
      x: 993,
      y: 430,
      width: 10,
      height: 208,
      rx: 5,
      fill: 'var(--sk-blue-mid)',
      opacity: 0,
    });
    const slowRunBar = makeEl('rect', {
      x: 246,
      y: 703,
      width: 752,
      height: 10,
      rx: 5,
      fill: 'var(--sk-blue-mid)',
      opacity: 0,
    });

    g.appendChild(slowRiseBar);
    g.appendChild(slowRunBar);
    g.appendChild(fastRiseBar);
    g.appendChild(fastRunBar);

    return {
      holdFastTokens,
      holdSlowTokens,
      fastRiseBar,
      fastRunBar,
      slowRiseBar,
      slowRunBar,
    };
  }

  function extractSlopeRefs(groupEl, triEl) {
    const riseDecor = [];
    if (groupEl) {
      const ch = groupEl.children;
      for (let i = 0; i < ch.length; i++) {
        const el = ch[i];
        const tag = el.tagName ? el.tagName.toLowerCase() : '';
        if ((tag === 'line' || tag === 'polygon') && el !== triEl) {
          riseDecor.push(el);
        }
      }
    }
    return riseDecor;
  }

  function extractSlopeTextRef(textEl) {
    if (!textEl) return null;
    const unitSpan = textEl.querySelector('tspan');
    let numNode = textEl.firstChild;
    if (!numNode || numNode.nodeType !== 3) {
      numNode = document.createTextNode('');
      textEl.insertBefore(numNode, unitSpan || null);
    }
    return { el: textEl, numNode: numNode, unitSpan: unitSpan };
  }

  function positionHoldToken(el, sx, sy, tx, progress, alphaScale) {
    if (progress <= 0 || progress >= 1 || alphaScale <= 0.01) {
      setAttr(el, 'opacity', '0');
      return;
    }
    const p = easeInOut(progress);
    const hDist = Math.abs(tx - sx);
    const vDist = Math.abs(sy - PLAQUE_STEM_TOP);
    const total = hDist + vDist;
    const d = p * total;

    let cx;
    let cy;
    if (d <= hDist && hDist > 0.001) {
      const dir = tx >= sx ? 1 : -1;
      cx = sx + dir * d;
      cy = sy;
    } else {
      cx = tx;
      cy = sy - (d - hDist);
    }

    const fade = smoothstep(0, 0.1, progress) * (1 - smoothstep(0.84, 1.0, progress));
    setAttr(el, 'cx', cx.toFixed(1));
    setAttr(el, 'cy', cy.toFixed(1));
    setAttr(el, 'opacity', (fade * alphaScale).toFixed(3));
  }

  function updateBarFlight(el, startRect, endRect, progress, maxOpacity) {
    if (progress <= 0 || progress >= 1 || maxOpacity <= 0.01) {
      setAttr(el, 'opacity', '0');
      return;
    }
    const e = easeInOut(progress);
    const x = lerp(startRect.x, endRect.x, e);
    const y = lerp(startRect.y, endRect.y, e);
    const w = lerp(startRect.w, endRect.w, e);
    const h = lerp(startRect.h, endRect.h, e);
    const fade = smoothstep(0, 0.14, progress) * (1 - smoothstep(0.82, 1.0, progress));
    setAttr(el, 'x', x.toFixed(1));
    setAttr(el, 'y', y.toFixed(1));
    setAttr(el, 'width', w.toFixed(1));
    setAttr(el, 'height', h.toFixed(1));
    setAttr(el, 'opacity', (fade * maxOpacity).toFixed(3));
  }

  function scalePopTransform(cx, cy, triggerElapsed) {
    if (triggerElapsed < 0 || triggerElapsed > 0.45) return '';
    const p = clamp(triggerElapsed / 0.45, 0, 1);
    const s = 1 + 0.16 * Math.exp(-6.5 * p) * Math.sin(10.5 * p);
    return 'translate(' + cx + ' ' + cy + ') scale(' + s.toFixed(3) + ') translate(' + (-cx) + ' ' + (-cy) + ')';
  }

  function updateTraces(tCur, traceAlpha, fastRampColor) {
    const x0s = X0.toFixed(1);
    const y0s = mapY(Y_START).toFixed(1);

    // Fast ramp trace (0..2)
    if (tCur <= 0.005) {
      setAttr(refs.traceFastRamp, 'd', 'M' + x0s + ' ' + y0s);
      setAttr(refs.traceFastRamp, 'opacity', '0');
    } else {
      const trEnd = Math.min(tCur, RAMP_FAST);
      const xr = mapX(trEnd).toFixed(1);
      const yr = traceYFast(trEnd).toFixed(1);
      setAttr(refs.traceFastRamp, 'd', 'M' + x0s + ' ' + y0s + ' L' + xr + ' ' + yr);
      setAttr(refs.traceFastRamp, 'stroke', fastRampColor);
      setAttr(refs.traceFastRamp, 'opacity', traceAlpha.toFixed(3));
    }

    // Fast hold trace (2..8)
    if (tCur <= RAMP_FAST + 0.005) {
      const x2s = mapX(RAMP_FAST).toFixed(1);
      const y2s = traceYFast(RAMP_FAST).toFixed(1);
      setAttr(refs.traceFastHold, 'd', 'M' + x2s + ' ' + y2s);
      setAttr(refs.traceFastHold, 'opacity', '0');
    } else {
      const x2s = mapX(RAMP_FAST).toFixed(1);
      const y2s = traceYFast(RAMP_FAST).toFixed(1);
      const xh = mapX(tCur).toFixed(1);
      const yh = traceYFast(tCur).toFixed(1);
      setAttr(refs.traceFastHold, 'd', 'M' + x2s + ' ' + y2s + ' L' + xh + ' ' + yh);
      setAttr(refs.traceFastHold, 'opacity', traceAlpha.toFixed(3));
    }

    // Slow dashed trace (0..4..8), rebuilt cleanly so dash pattern never shifts or distorts
    if (tCur <= 0.005) {
      setAttr(refs.traceSlow, 'd', 'M' + x0s + ' ' + y0s);
      setAttr(refs.traceSlow, 'opacity', '0');
    } else if (tCur <= RAMP_SLOW) {
      const xs = mapX(tCur).toFixed(1);
      const ys = traceYSlow(tCur).toFixed(1);
      setAttr(refs.traceSlow, 'd', 'M' + x0s + ' ' + y0s + ' L' + xs + ' ' + ys);
      setAttr(refs.traceSlow, 'opacity', traceAlpha.toFixed(3));
    } else {
      const x4s = mapX(RAMP_SLOW).toFixed(1);
      const y4s = traceYSlow(RAMP_SLOW).toFixed(1);
      const xs = mapX(tCur).toFixed(1);
      const ys = traceYSlow(tCur).toFixed(1);
      setAttr(refs.traceSlow, 'd', 'M' + x0s + ' ' + y0s + ' L' + x4s + ' ' + y4s + ' L' + xs + ' ' + ys);
      setAttr(refs.traceSlow, 'opacity', traceAlpha.toFixed(3));
    }
  }

  function updateCabins(tCur, tGlobal, arriveElapsed, cabinAlpha, accentColor) {
    const xBase = mapX(tCur);
    const yFast = traceYFast(tCur) - FAST_OFFSET; // hub cy=-4 aligns on traceYFast
    const ySlow = traceYSlow(tCur) - SLOW_OFFSET; // hub cy=+4 aligns on traceYSlow

    // Subtle bumper cushion spring on arrival + independent quiet suspension breathing
    let dxFast = 0;
    let dxSlow = 0;
    let dyFast = 0;
    let dySlow = 0;
    if (arriveElapsed >= 0) {
      const springF = 2.4 * Math.exp(-5.2 * arriveElapsed) * Math.sin(17.5 * arriveElapsed);
      const springS = 2.2 * Math.exp(-4.6 * arriveElapsed) * Math.sin(14.0 * arriveElapsed);
      dxFast = springF - 0.55 + 0.55 * Math.sin(tGlobal * 1.45);
      dxSlow = springS - 0.55 + 0.55 * Math.sin(tGlobal * 1.15 + 1.4);
      dyFast = 0.55 * Math.sin(tGlobal * 2.15);
      dySlow = 0.55 * Math.sin(tGlobal * 1.65 + 1.9);
    }

    setAttr(refs.cabinFast, 'transform', 'translate(' + (xBase + dxFast).toFixed(1) + ' ' + (yFast + dyFast).toFixed(1) + ')');
    setAttr(refs.cabinSlow, 'transform', 'translate(' + (xBase + dxSlow).toFixed(1) + ' ' + (ySlow + dySlow).toFixed(1) + ')');
    setAttr(refs.cabinFast, 'opacity', cabinAlpha.toFixed(3));
    setAttr(refs.cabinSlow, 'opacity', cabinAlpha.toFixed(3));

    setAttr(refs.cabinFastBeacon, 'fill', accentColor);
    setAttr(refs.cabinFastHub, 'stroke', accentColor);
  }

  function hideSlopeLayer() {
    setAttr(refs.slopeFast, 'opacity', '0');
    setAttr(refs.slopeSlow, 'opacity', '0');
    setAttr(refs.fastRiseBar, 'opacity', '0');
    setAttr(refs.fastRunBar, 'opacity', '0');
    setAttr(refs.slowRiseBar, 'opacity', '0');
    setAttr(refs.slowRunBar, 'opacity', '0');
  }

  function hideHoldTokensAndDots() {
    for (let i = 0; i < holdTimes.length; i++) {
      setAttr(refs.holdFastTokens[i], 'opacity', '0');
      setAttr(refs.holdSlowTokens[i], 'opacity', '0');
      setAttr(refs.holdDotsFast[i], 'opacity', '0');
      setAttr(refs.holdDotsSlow[i], 'opacity', '0');
    }
  }

  function renderHoldStage(tCur, u, sweepEnd, fadeAlpha, mode) {
    // mode: 'active' (Step 1 & 3 live window) or 'quiet' (Step 2 supporting context)
    const isQuiet = mode === 'quiet';
    const windowMaxAlpha = isQuiet ? 0.55 : 0.92;
    const dotMaxAlpha = isQuiet ? 0.55 : 1.0;

    if (tCur < HOLD_START) {
      setAttr(refs.windowFast, 'opacity', '0');
      setAttr(refs.windowSlow, 'opacity', '0');
      for (let i = 0; i < holdTimes.length; i++) {
        setAttr(refs.holdDotsFast[i], 'opacity', '0');
        setAttr(refs.holdDotsSlow[i], 'opacity', '0');
        setAttr(refs.holdFastTokens[i], 'opacity', '0');
        setAttr(refs.holdSlowTokens[i], 'opacity', '0');
      }
      if (isQuiet) {
        setText(refs.meanFast, formatNum(meanFastFull));
        setText(refs.meanSlow, formatNum(meanSlowFull));
        setAttr(refs.meanFast, 'opacity', '0.72');
        setAttr(refs.meanSlow, 'opacity', '0.72');
        setAttr(refs.meanFast, 'transform', '');
        setAttr(refs.meanSlow, 'transform', '');
      } else {
        setText(refs.meanFast, '–');
        setText(refs.meanSlow, '–');
        setAttr(refs.meanFast, 'opacity', '0.88');
        setAttr(refs.meanSlow, 'opacity', '0.88');
        setAttr(refs.meanFast, 'transform', '');
        setAttr(refs.meanSlow, 'transform', '');
      }
      return;
    }

    // Hold window rails growing across [4, tCur]
    const xEnd = mapX(Math.min(tCur, HOLD_END)).toFixed(1);
    setAttr(refs.windowFast, 'x2', xEnd);
    setAttr(refs.windowSlow, 'x2', xEnd);
    setAttr(refs.windowFast, 'opacity', (windowMaxAlpha * fadeAlpha).toFixed(3));
    setAttr(refs.windowSlow, 'opacity', (windowMaxAlpha * fadeAlpha).toFixed(3));

    // Computed running means from actual sampled arrays
    const liveFast = computeHoldMean(fastArr, tCur);
    const liveSlow = computeHoldMean(slowArr, tCur);
    setText(refs.meanFast, formatNum(liveFast));
    setText(refs.meanSlow, formatNum(liveSlow));
    setAttr(refs.meanFast, 'opacity', isQuiet ? '0.76' : '1');
    setAttr(refs.meanSlow, 'opacity', isQuiet ? '0.76' : '1');

    // Subtle pop on plaques right when the last sample enters the conduit
    const ambientStart = sweepEnd + TOKEN_TRAVEL;
    if (!isQuiet && u >= ambientStart) {
      const tf = scalePopTransform(FAST_MEAN_CX, FAST_MEAN_CY, u - ambientStart);
      const ts = scalePopTransform(SLOW_MEAN_CX, SLOW_MEAN_CY, u - ambientStart - 0.08);
      setAttr(refs.meanFast, 'transform', tf);
      setAttr(refs.meanSlow, 'transform', ts);
    } else {
      setAttr(refs.meanFast, 'transform', '');
      setAttr(refs.meanSlow, 'transform', '');
    }

    // Hold sample dots pop in as cursor passes each 0.5 s sample
    const sweepRate = T_END / sweepEnd;
    for (let i = 0; i < holdTimes.length; i++) {
      const ht = holdTimes[i];
      const passU = ht / sweepRate;
      const dotIn = smoothstep(passU - 0.04, passU + 0.14, u);
      const da = (dotIn * dotMaxAlpha * fadeAlpha).toFixed(3);
      setAttr(refs.holdDotsFast[i], 'opacity', da);
      setAttr(refs.holdDotsSlow[i], 'opacity', da);
    }

    // Hold tokens: arrival stream during sweep, calm staggered ambient stream during hold
    const yFastBeam = mapY(Y_HOLD) + FAST_OFFSET;
    const ySlowBeam = mapY(Y_HOLD) + SLOW_OFFSET;
    if (u < ambientStart) {
      for (let i = 0; i < holdTimes.length; i++) {
        const passU = holdTimes[i] / sweepRate;
        const p = (u - passU) / TOKEN_TRAVEL;
        const sx = mapX(holdTimes[i]);
        positionHoldToken(refs.holdFastTokens[i], sx, yFastBeam, PLAQUE_FAST_X, p, (isQuiet ? 0.55 : 0.95) * fadeAlpha);
        positionHoldToken(refs.holdSlowTokens[i], sx, ySlowBeam, PLAQUE_SLOW_X, p, (isQuiet ? 0.55 : 0.95) * fadeAlpha);
      }
    } else {
      // Hide unused pool slots cleanly
      for (let i = 3; i < holdTimes.length; i++) {
        setAttr(refs.holdFastTokens[i], 'opacity', '0');
        setAttr(refs.holdSlowTokens[i], 'opacity', '0');
      }
      // 3 calm staggered loops per beam feeding straight up the plaque stems
      const sampleIdxs = [0, 2, 4];
      const amp = (isQuiet ? 0.36 : 0.62) * fadeAlpha;
      for (let k = 0; k < 3; k++) {
        const sx = mapX(holdTimes[sampleIdxs[k]]);
        const pf = ((u - ambientStart) * 0.48 + k / 3) % 1;
        const ps = ((u - ambientStart) * 0.41 + k / 3 + 0.17) % 1;
        positionHoldToken(refs.holdFastTokens[k], sx, yFastBeam, PLAQUE_FAST_X, pf, amp);
        positionHoldToken(refs.holdSlowTokens[k], sx, ySlowBeam, PLAQUE_SLOW_X, ps, amp);
      }
    }
  }

  function renderSlopeMechanics(tCur, u, sweepEnd, fadeAlpha) {
    const sweepRate = T_END / sweepEnd;
    const uFastEnd = RAMP_FAST / sweepRate; // 1.2 s when sweep = 4.8 s
    const uSlowEnd = RAMP_SLOW / sweepRate; // 2.4 s when sweep = 4.8 s

    setAttr(refs.slopeFast, 'opacity', fadeAlpha.toFixed(3));
    setAttr(refs.slopeSlow, 'opacity', fadeAlpha.toFixed(3));

    const x0s = X0.toFixed(1);
    const y0s = mapY(Y_START).toFixed(1);

    // --- Fast triangle (0..2 s) ---
    if (tCur <= 0.02) {
      setAttr(refs.triFast, 'opacity', '0');
      setAttr(refs.triFast, 'points', x0s + ',' + y0s + ' ' + x0s + ',' + y0s + ' ' + x0s + ',' + y0s);
    } else {
      const tf = Math.min(tCur, RAMP_FAST);
      const xf = mapX(tf).toFixed(1);
      const yf = mapY(evalFast(tf)).toFixed(1);
      setAttr(refs.triFast, 'points', x0s + ',' + y0s + ' ' + xf + ',' + y0s + ' ' + xf + ',' + yf);
      setAttr(refs.triFast, 'opacity', '1');
    }

    const fastArrowAlpha = smoothstep(uFastEnd, uFastEnd + 0.22, u);
    for (let i = 0; i < refs.fastRiseDecor.length; i++) {
      setAttr(refs.fastRiseDecor[i], 'opacity', fastArrowAlpha.toFixed(3));
    }
    setText(refs.riseFastVal, formatNum(fastStats.rise) + ' m/s²');
    setAttr(refs.riseFastVal, 'opacity', fastArrowAlpha.toFixed(3));
    setText(refs.runFastVal, formatNum(fastStats.run) + ' s');
    setAttr(refs.runFast, 'opacity', fastArrowAlpha.toFixed(3));

    // Fast length bars travel into slope result
    const fastBarStart = uFastEnd + 0.12;
    const fastBarEnd = fastBarStart + BAR_TRAVEL;
    const fastRiseRect = { x: 617, y: 430, w: 10, h: 208 };
    const fastRunRect = { x: 246, y: 669, w: 376, h: 10 };
    const fastRiseDest = { x: 536, y: 607, w: 8, h: 24 };
    const fastRunDest = { x: 528, y: 615, w: 24, h: 8 };

    if (u < sweepEnd) {
      const pf = (u - fastBarStart) / BAR_TRAVEL;
      updateBarFlight(refs.fastRiseBar, fastRiseRect, fastRiseDest, pf, 0.92 * fadeAlpha);
      updateBarFlight(refs.fastRunBar, fastRunRect, fastRunDest, pf, 0.92 * fadeAlpha);
    } else if (u >= 5.0) {
      const echoF = ((u - 5.0) % 2.6) / 0.85;
      updateBarFlight(refs.fastRiseBar, fastRiseRect, fastRiseDest, echoF, 0.42 * fadeAlpha);
      updateBarFlight(refs.fastRunBar, fastRunRect, fastRunDest, echoF, 0.42 * fadeAlpha);
    } else {
      setAttr(refs.fastRiseBar, 'opacity', '0');
      setAttr(refs.fastRunBar, 'opacity', '0');
    }

    if (u < fastBarEnd) {
      const qAlpha = smoothstep(0.55, 0.85, tCur);
      setSlopeDisplay(refs.slopeFastValRef, '–', '');
      setAttr(refs.slopeFastResult, 'opacity', qAlpha.toFixed(3));
      setAttr(refs.slopeFastVal, 'transform', '');
    } else {
      setSlopeDisplay(refs.slopeFastValRef, formatNum(fastStats.slope) + ' ', 'm/s³');
      setAttr(refs.slopeFastResult, 'opacity', '1');
      setAttr(refs.slopeFastVal, 'transform', scalePopTransform(FAST_SLOPE_CX, FAST_SLOPE_CY, u - fastBarEnd));
    }

    // --- Slow triangle (0..4 s) ---
    if (tCur <= 0.02) {
      setAttr(refs.triSlow, 'opacity', '0');
      setAttr(refs.triSlow, 'points', x0s + ',' + y0s + ' ' + x0s + ',' + y0s + ' ' + x0s + ',' + y0s);
    } else {
      const ts = Math.min(tCur, RAMP_SLOW);
      const xs = mapX(ts).toFixed(1);
      const ys = mapY(evalSlow(ts)).toFixed(1);
      setAttr(refs.triSlow, 'points', x0s + ',' + y0s + ' ' + xs + ',' + y0s + ' ' + xs + ',' + ys);
      setAttr(refs.triSlow, 'opacity', '1');
    }

    const slowArrowAlpha = smoothstep(uSlowEnd, uSlowEnd + 0.22, u);
    for (let i = 0; i < refs.slowRiseDecor.length; i++) {
      setAttr(refs.slowRiseDecor[i], 'opacity', slowArrowAlpha.toFixed(3));
    }
    setText(refs.riseSlowVal, formatNum(slowStats.rise) + ' m/s²');
    setAttr(refs.riseSlowVal, 'opacity', slowArrowAlpha.toFixed(3));
    setText(refs.runSlowVal, formatNum(slowStats.run) + ' s');
    setAttr(refs.runSlow, 'opacity', slowArrowAlpha.toFixed(3));

    const slowBarStart = uSlowEnd + 0.12;
    const slowBarEnd = slowBarStart + BAR_TRAVEL;
    const slowRiseRect = { x: 993, y: 430, w: 10, h: 208 };
    const slowRunRect = { x: 246, y: 703, w: 752, h: 10 };
    const slowRiseDest = { x: 806, y: 576, w: 8, h: 24 };
    const slowRunDest = { x: 798, y: 584, w: 24, h: 8 };

    if (u < sweepEnd) {
      const ps = (u - slowBarStart) / BAR_TRAVEL;
      updateBarFlight(refs.slowRiseBar, slowRiseRect, slowRiseDest, ps, 0.9 * fadeAlpha);
      updateBarFlight(refs.slowRunBar, slowRunRect, slowRunDest, ps, 0.9 * fadeAlpha);
    } else if (u >= 5.9) {
      const echoS = ((u - 5.9) % 3.1) / 0.9;
      updateBarFlight(refs.slowRiseBar, slowRiseRect, slowRiseDest, echoS, 0.4 * fadeAlpha);
      updateBarFlight(refs.slowRunBar, slowRunRect, slowRunDest, echoS, 0.4 * fadeAlpha);
    } else {
      setAttr(refs.slowRiseBar, 'opacity', '0');
      setAttr(refs.slowRunBar, 'opacity', '0');
    }

    if (u < slowBarEnd) {
      const qAlpha = smoothstep(2.2, 2.55, tCur);
      setSlopeDisplay(refs.slopeSlowValRef, '–', '');
      setAttr(refs.slopeSlowResult, 'opacity', qAlpha.toFixed(3));
      setAttr(refs.slopeSlowVal, 'transform', '');
    } else {
      setSlopeDisplay(refs.slopeSlowValRef, formatNum(slowStats.slope) + ' ', 'm/s³');
      setAttr(refs.slopeSlowResult, 'opacity', '1');
      setAttr(refs.slopeSlowVal, 'transform', scalePopTransform(SLOW_SLOPE_CX, SLOW_SLOPE_CY, u - slowBarEnd));
    }
  }

  function renderFrame(t, stepStart) {
    if (!refs) return;
    const elapsed = Math.max(0, t - stepStart);

    if (currentStep <= 1) {
      const cycleIdx = Math.floor(elapsed / S1_CYCLE);
      const u = elapsed - cycleIdx * S1_CYCLE;
      const tCur = clamp((u / S1_SWEEP) * T_END, T_START, T_END);

      const fadeOut = 1 - smoothstep(S1_FADE, S1_CYCLE, u);
      const fadeInLoop = cycleIdx > 0 ? smoothstep(0, 0.25, u) : 1;
      const fadeInStep = (prevStep !== null && prevStep !== currentStep) ? smoothstep(0, 0.25, elapsed) : 1;
      const alpha = fadeOut * fadeInLoop * fadeInStep;

      // In Step 1 orange belongs to the common hold stage
      const holdHighlight = tCur >= HOLD_START ? 1 : 0.48;
      setAttr(refs.holdBand, 'fill', tCur >= HOLD_START ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
      setAttr(refs.holdBand, 'opacity', (0.55 + 0.4 * holdHighlight).toFixed(3));
      setAttr(refs.holdHeader, 'opacity', (tCur >= HOLD_START ? 1 : 0.58).toFixed(3));

      hideSlopeLayer();
      updateTraces(tCur, alpha, 'var(--sk-blue-mid)');

      const xCur = mapX(tCur).toFixed(1);
      setAttr(refs.cursorLine, 'x1', xCur);
      setAttr(refs.cursorLine, 'x2', xCur);
      const cursorBreath = u >= S1_SWEEP ? 0.42 + 0.34 * (0.5 + 0.5 * Math.sin(t * 2.2)) : 0.85;
      setAttr(refs.cursorLine, 'opacity', (cursorBreath * alpha).toFixed(3));

      const arriveElapsed = u >= S1_SWEEP ? u - S1_SWEEP : -1;
      updateCabins(tCur, t, arriveElapsed, alpha, 'var(--sk-blue-mid)');
      renderHoldStage(tCur, u, S1_SWEEP, alpha, 'active');
      return;
    }

    if (currentStep === 2) {
      const cycleIdx = Math.floor(elapsed / S2_CYCLE);
      const u = elapsed - cycleIdx * S2_CYCLE;
      const tCur = clamp((u / S2_SWEEP) * T_END, T_START, T_END);

      const fadeOut = 1 - smoothstep(S2_FADE, S2_CYCLE, u);
      const fadeInLoop = cycleIdx > 0 ? smoothstep(0, 0.25, u) : 1;
      const fadeInStep = (prevStep !== null && prevStep !== currentStep) ? smoothstep(0, 0.25, elapsed) : 1;
      const alpha = fadeOut * fadeInLoop * fadeInStep;

      // In Step 2 orange shifts cleanly onto the steeper fast ramp and its triangle
      setAttr(refs.holdBand, 'fill', 'var(--sk-pale-strong)');
      setAttr(refs.holdBand, 'opacity', '0.72');
      setAttr(refs.holdHeader, 'opacity', '0.68');

      updateTraces(tCur, alpha, 'var(--sk-accent)');
      renderSlopeMechanics(tCur, u, S2_SWEEP, alpha);

      const xCur = mapX(tCur).toFixed(1);
      setAttr(refs.cursorLine, 'x1', xCur);
      setAttr(refs.cursorLine, 'x2', xCur);
      const cursorBreath = u >= S2_SWEEP ? 0.4 + 0.32 * (0.5 + 0.5 * Math.sin(t * 2.1)) : 0.8;
      setAttr(refs.cursorLine, 'opacity', (cursorBreath * alpha).toFixed(3));

      const arriveElapsed = u >= S2_SWEEP ? u - S2_SWEEP : -1;
      updateCabins(tCur, t, arriveElapsed, alpha, 'var(--sk-accent)');
      renderHoldStage(tCur, u, S2_SWEEP, alpha, 'quiet');
      return;
    }

    // Step 3: full comparative replay with live ramp and hold phase windows updating
    const cycleIdx = Math.floor(elapsed / S3_CYCLE);
    const u = elapsed - cycleIdx * S3_CYCLE;
    const tCur = clamp((u / S3_SWEEP) * T_END, T_START, T_END);

    const fadeOut = 1 - smoothstep(S3_FADE, S3_CYCLE, u);
    const fadeInLoop = cycleIdx > 0 ? smoothstep(0, 0.25, u) : 1;
    const fadeInStep = (prevStep !== null && prevStep !== currentStep) ? smoothstep(0, 0.25, elapsed) : 1;
    const alpha = fadeOut * fadeInLoop * fadeInStep;

    setAttr(refs.holdBand, 'fill', 'var(--sk-pale-strong)');
    setAttr(refs.holdBand, 'opacity', (tCur >= HOLD_START ? 1 : 0.5).toFixed(3));
    setAttr(refs.holdHeader, 'opacity', (tCur >= HOLD_START ? 1 : 0.62).toFixed(3));

    updateTraces(tCur, alpha, 'var(--sk-accent)');
    renderSlopeMechanics(tCur, u, S3_SWEEP, alpha);

    const xCur = mapX(tCur).toFixed(1);
    setAttr(refs.cursorLine, 'x1', xCur);
    setAttr(refs.cursorLine, 'x2', xCur);
    const cursorBreath = u >= S3_SWEEP ? 0.44 + 0.36 * (0.5 + 0.5 * Math.sin(t * 2.0)) : 0.85;
    setAttr(refs.cursorLine, 'opacity', (cursorBreath * alpha).toFixed(3));

    const arriveElapsed = u >= S3_SWEEP ? u - S3_SWEEP : -1;
    updateCabins(tCur, t, arriveElapsed, alpha, 'var(--sk-accent)');
    renderHoldStage(tCur, u, S3_SWEEP, alpha, 'active');
  }

  return {
    setup(api) {
      const slide = api && api.slide;
      if (!slide) return;
      const q = (id) => slide.querySelector('#' + id);

      cache = new WeakMap();
      buildDataArrays();

      const gridG = q('recipe-signal-grid-lines');
      const beamG = q('recipe-signal-beam-rivets');
      const ticksG = q('recipe-signal-axis-ticks');
      const dotsG = q('recipe-signal-hold-dots');
      const tokensG = q('recipe-signal-fly-tokens');

      populateGrid(gridG);
      populateBeamRivets(beamG);
      populateAxisTicks(ticksG);
      const dots = populateHoldDots(dotsG);
      const tokens = populateFlyTokens(tokensG);

      const slopeFast = q('recipe-signal-slope-fast');
      const slopeSlow = q('recipe-signal-slope-slow');
      const triFast = q('recipe-signal-tri-fast');
      const triSlow = q('recipe-signal-tri-slow');
      const cabinFast = q('recipe-signal-cabin-fast');
      const cabinSlow = q('recipe-signal-cabin-slow');

      refs = {
        holdBand: q('recipe-signal-hold-band'),
        holdHeader: q('recipe-signal-hold-header'),
        meanFast: q('recipe-signal-mean-fast'),
        meanSlow: q('recipe-signal-mean-slow'),

        traceSlow: q('recipe-signal-trace-slow'),
        traceFastHold: q('recipe-signal-trace-fast-hold'),
        traceFastRamp: q('recipe-signal-trace-fast-ramp'),
        cursorLine: q('recipe-signal-cursor-line'),

        windowFast: q('recipe-signal-window-fast'),
        windowSlow: q('recipe-signal-window-slow'),

        cabinFast: cabinFast,
        cabinSlow: cabinSlow,
        cabinFastBeacon: cabinFast ? cabinFast.querySelector('path') : null,
        cabinFastHub: cabinFast ? cabinFast.querySelector('circle[cy="-4"]') : null,

        slopeFast: slopeFast,
        slopeSlow: slopeSlow,
        triFast: triFast,
        triSlow: triSlow,
        fastRiseDecor: extractSlopeRefs(slopeFast, triFast),
        slowRiseDecor: extractSlopeRefs(slopeSlow, triSlow),
        riseFastVal: q('recipe-signal-rise-fast-val'),
        riseSlowVal: q('recipe-signal-rise-slow-val'),
        runFast: q('recipe-signal-run-fast'),
        runSlow: q('recipe-signal-run-slow'),
        runFastVal: q('recipe-signal-run-fast-val'),
        runSlowVal: q('recipe-signal-run-slow-val'),
        slopeFastResult: q('recipe-signal-slope-fast-result'),
        slopeSlowResult: q('recipe-signal-slope-slow-result'),
        slopeFastVal: q('recipe-signal-slope-fast-val'),
        slopeSlowVal: q('recipe-signal-slope-slow-val'),
        slopeFastValRef: extractSlopeTextRef(q('recipe-signal-slope-fast-val')),
        slopeSlowValRef: extractSlopeTextRef(q('recipe-signal-slope-slow-val')),

        holdDotsFast: dots.fastDots,
        holdDotsSlow: dots.slowDots,
        holdFastTokens: tokens.holdFastTokens,
        holdSlowTokens: tokens.holdSlowTokens,
        fastRiseBar: tokens.fastRiseBar,
        fastRunBar: tokens.fastRunBar,
        slowRiseBar: tokens.slowRiseBar,
        slowRunBar: tokens.slowRunBar,
      };

      // Initialize dynamic outputs cleanly before first frame
      currentStep = 1;
      prevStep = null;
      stepStartedLocal = (api && Number.isFinite(api.stepStarted)) ? api.stepStarted : 0;

      hideSlopeLayer();
      hideHoldTokensAndDots();
      setText(refs.meanFast, '–');
      setText(refs.meanSlow, '–');
      setSlopeDisplay(refs.slopeFastValRef, '–', '');
      setSlopeDisplay(refs.slopeSlowValRef, '–', '');
      setText(refs.riseFastVal, formatNum(fastStats.rise) + ' m/s²');
      setText(refs.runFastVal, formatNum(fastStats.run) + ' s');
      setText(refs.riseSlowVal, formatNum(slowStats.rise) + ' m/s²');
      setText(refs.runSlowVal, formatNum(slowStats.run) + ' s');

      renderFrame(stepStartedLocal, stepStartedLocal);
    },

    step(n, api) {
      const next = Math.max(1, Math.min(3, Math.round(n || 1)));
      if (next !== currentStep) {
        prevStep = currentStep;
        currentStep = next;
      }
      if (api && Number.isFinite(api.stepStarted)) {
        stepStartedLocal = api.stepStarted;
      }
      if (refs) {
        const start = (api && Number.isFinite(api.stepStarted)) ? api.stepStarted : stepStartedLocal;
        renderFrame(start, start);
      }
    },

    draw(api, t, dt) {
      if (!refs) return;
      const start = (api && Number.isFinite(api.stepStarted)) ? api.stepStarted : stepStartedLocal;
      renderFrame(Number.isFinite(t) ? t : 0, start);
    },

    dispose() {
      refs = null;
      cache = new WeakMap();
      timeArr = [];
      fastArr = [];
      slowArr = [];
      holdTimes = [];
      holdFastIdx = [];
      holdSlowIdx = [];
      prevStep = null;
      currentStep = 1;
      stepStartedLocal = 0;
    },
  };
})());

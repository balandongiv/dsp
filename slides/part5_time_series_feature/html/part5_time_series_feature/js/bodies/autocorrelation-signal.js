Scene.register('autocorrelation-signal', (function () {
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const ID = 'autocorrelation-signal';

  // Exact teaching series from slide text: six alternating +/-1 samples (displayed index 1..6)
  const DATA = Array.from({ length: 6 }, (_, i) => (i % 2 === 0 ? 1 : -1));
  const N = DATA.length;

  // Coordinate contract (matches scene.svg.js)
  const X0 = 408;
  const DX = 132;
  const Y_TOP0 = 404;
  const Y_BOT0 = 486;
  const STEM_H = 30;
  const RAIL_DROP = 30;
  const DY_EVEN = -14;
  const DY_ODD = 20;
  const DY_GLIDE = 8;

  const OVERLAP_X0 = 374;
  const OVERLAP_W0 = 728;

  const ZERO_Y = 708;
  const Y_PLUS1 = 632;
  const Y_MINUS1 = 784;
  const H_BAR = 76;
  const LAG_X = [0, 376, 562, 732, 886];
  const TILE_W = 22;
  const TILE_GAP = 7;

  const RESULT_Y_TOP = 685;
  const RESULT_Y_BOT = 761;

  const CYCLE_1 = 9.4;
  const CYCLE_2 = 9.0;
  const CYCLE_3 = 10.0;

  // Precompute all exact lag pairs, products, counts, averages, and chart tile slots from DATA
  const LAG_STATS = [];
  for (let lag = 0; lag <= 4; lag++) {
    const pairs = [];
    let sum = 0;
    const count = N - lag;
    const colCX = lag >= 1 ? LAG_X[lag] : 0;
    const totalW = count * TILE_W + (count - 1) * TILE_GAP;
    const leftX = colCX - totalW / 2;

    for (let k = 0; k < count; k++) {
      const topIdx = lag + k;
      const botIdx = k;
      const topVal = DATA[topIdx];
      const botVal = DATA[botIdx];
      const prod = topVal * botVal;
      sum += prod;
      const tileX = leftX + k * (TILE_W + TILE_GAP);
      pairs.push({
        k,
        topIdx,
        botIdx,
        topVal,
        botVal,
        prod,
        slotX: X0 + topIdx * DX,
        tileX,
        tileCX: tileX + TILE_W / 2,
      });
    }
    LAG_STATS[lag] = {
      lag,
      count,
      sum,
      avg: sum / count,
      colCX,
      leftX,
      rightX: leftX + totalW,
      pairs,
    };
  }

  // Mapping helpers (single source of truth for positions)
  function xSlot(s) {
    return X0 + s * DX;
  }
  function yTopTip(v) {
    return Y_TOP0 - v * STEM_H;
  }
  function yBotTip(v) {
    return Y_BOT0 - v * STEM_H;
  }
  function yFromVal(v) {
    return ZERO_Y - v * H_BAR;
  }
  function restDy(lag) {
    if (lag === 0) return 0;
    return lag % 2 === 0 ? DY_EVEN : DY_ODD;
  }
  function sliderX(lag) {
    if (lag <= 0) return 366;
    if (lag < 1) return lerp(366, 474, lag);
    return X0 + (lag - 0.5) * DX;
  }
  function sliderY(dyBot) {
    return dyBot < 0 ? 442 + (dyBot / Math.abs(DY_EVEN)) * 6 : 442 + (dyBot / DY_ODD) * 11;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }
  function lerp(a, b, u) {
    return a + (b - a) * u;
  }
  function easeInOut(u) {
    const t = clamp(u, 0, 1);
    return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
  }
  function easeOutCubic(u) {
    const t = clamp(u, 0, 1);
    return 1 - Math.pow(1 - t, 3);
  }
  function smoothstep(u) {
    const t = clamp(u, 0, 1);
    return t * t * (3 - 2 * t);
  }
  function formatSigned(v) {
    if (Math.abs(v) < 1e-6) return '0';
    const absV = Math.abs(v);
    const numStr = Math.abs(absV - Math.round(absV)) < 1e-4 ? String(Math.round(absV)) : absV.toFixed(1);
    return v < 0 ? '\u2212' + numStr : '+' + numStr;
  }

  // Smooth vertical clearance when sliding between integer lags
  function glideDy(fromLag, toLag, u) {
    const y0 = restDy(Math.round(fromLag));
    const y1 = restDy(Math.round(toLag));
    if (Math.abs(fromLag - toLag) < 1e-3) return y1;
    // Same side (e.g. 4->2, 3->1): gentle lift-arch to glide clear of teeth
    if (Math.round(fromLag) > 0 && Math.round(toLag) > 0 && y0 === y1) {
      const arch = Math.sin(clamp(u, 0, 1) * Math.PI);
      const liftTo = y0 < 0 ? 4 : 10;
      return y0 + (liftTo - y0) * arch;
    }
    // Returning to rest lag 0 from closed zip
    if (Math.round(toLag) === 0 && y0 < 0) {
      const arch = Math.sin(clamp(u, 0, 1) * Math.PI) * 5;
      return lerp(y0, y1, smoothstep(u)) + arch;
    }
    // Opposite parity (0->1, 1->2, 2->3, 3->4): smooth transition passing through DY_GLIDE
    if (u < 0.45) return lerp(y0, DY_GLIDE, smoothstep(u / 0.45));
    if (u < 0.6) return DY_GLIDE;
    return lerp(DY_GLIDE, y1, smoothstep((u - 0.6) / 0.4));
  }

  // Damped mechanical settle + subtle continuous breathing motion
  function settleDyOffset(targetLag, sinceArr, t) {
    if (sinceArr < 0) return 0;
    const breathGate = clamp(sinceArr * 3, 0, 1);
    if (targetLag === 0) {
      return 0.9 * Math.sin(t * 2.1) * breathGate;
    }
    if (targetLag % 2 === 0) {
      // Closed zip click up, soft harmonic pulse while locked
      const click = -4.2 * Math.exp(-10 * sinceArr) * Math.sin(22 * sinceArr);
      const breath = 1.1 * Math.sin(t * 2.5) * breathGate;
      return click + breath;
    }
    // Sprung apart elastic recoil down, faint resisting tension breath
    const bounce = 5.5 * Math.exp(-7.5 * sinceArr) * Math.sin(18 * sinceArr);
    const breath = 1.4 * Math.sin(t * 3.8) * breathGate;
    return bounce + breath;
  }

  // Bezier helpers shared between trail-guide paths and flying product tiles
  function getPairCurve(lag, k, dyBot) {
    const p = LAG_STATS[lag].pairs[k];
    const yTopA = p.topVal > 0 ? 409 : 434;
    const yBotA = (p.botVal > 0 ? 456 : 485) + dyBot;
    const yStart = (yTopA + yBotA) / 2 + RAIL_DROP;
    const yEnd = p.prod > 0 ? ZERO_Y - H_BAR / 2 : ZERO_Y + H_BAR / 2;

    const p0 = { x: p.slotX, y: yStart };
    const p3 = { x: p.tileCX, y: yEnd };

    // Route smoothly clear of "Pair products" (x < 370, y 560..610) and "remember" (x >= 1030, y >= 580)
    const p1x = p.slotX > 990 ? (lag === 4 ? 975 : 955) : lerp(p.slotX, p.tileCX, 0.14);
    const p1y = p.slotX > 990 ? 526 : 538;
    const p2x = p.tileCX < 405 ? 460 : lerp(p.slotX, p.tileCX, 0.92);
    const p2y = p.tileCX < 405 ? 650 : (p.prod > 0 ? 580 : 592);

    return {
      p0,
      p1: { x: p1x, y: p1y },
      p2: { x: p2x, y: p2y },
      p3,
    };
  }

  function evalBezier(c, u) {
    const m = 1 - u;
    const m2 = m * m;
    const m3 = m2 * m;
    const u2 = u * u;
    const u3 = u2 * u;
    return {
      x: m3 * c.p0.x + 3 * m2 * u * c.p1.x + 3 * m * u2 * c.p2.x + u3 * c.p3.x,
      y: m3 * c.p0.y + 3 * m2 * u * c.p1.y + 3 * m * u2 * c.p2.y + u3 * c.p3.y,
    };
  }

  function curvePathD(c) {
    return (
      'M' +
      c.p0.x.toFixed(1) + ' ' + c.p0.y.toFixed(1) +
      ' C' +
      c.p1.x.toFixed(1) + ' ' + c.p1.y.toFixed(1) + ' ' +
      c.p2.x.toFixed(1) + ' ' + c.p2.y.toFixed(1) + ' ' +
      c.p3.x.toFixed(1) + ' ' + c.p3.y.toFixed(1)
    );
  }

  // Repelling zigzag spring path connecting opposing top and bottom teeth
  function springPathD(x, y1, y2, coils, amp) {
    const lead = 4;
    const ys = y1 + lead;
    const ye = y2 - lead;
    const span = Math.max(8, ye - ys);
    const step = span / (coils * 2);
    let d =
      'M' + (x - 8).toFixed(1) + ' ' + y1.toFixed(1) +
      ' L' + (x + 8).toFixed(1) + ' ' + y1.toFixed(1) +
      ' M' + x.toFixed(1) + ' ' + y1.toFixed(1) +
      ' L' + x.toFixed(1) + ' ' + ys.toFixed(1);
    for (let i = 0; i < coils * 2; i++) {
      const yy = ys + (i + 0.5) * step;
      const xx = x + (i % 2 === 0 ? amp : -amp);
      d += ' L' + xx.toFixed(1) + ' ' + yy.toFixed(1);
    }
    d +=
      ' L' + x.toFixed(1) + ' ' + ye.toFixed(1) +
      ' L' + x.toFixed(1) + ' ' + y2.toFixed(1) +
      ' M' + (x - 8).toFixed(1) + ' ' + y2.toFixed(1) +
      ' L' + (x + 8).toFixed(1) + ' ' + y2.toFixed(1);
    return d;
  }

  // SVG element & caching helpers
  function mkEl(tag, attrs, parent) {
    const el = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const k in attrs) el.setAttribute(k, attrs[k]);
    }
    if (parent) parent.appendChild(el);
    return el;
  }
  function setAttr(el, name, val) {
    const cache = el._ac || (el._ac = {});
    const s = typeof val === 'number' ? String(val) : val;
    if (cache[name] !== s) {
      cache[name] = s;
      el.setAttribute(name, s);
    }
  }
  function setText(el, str) {
    if (el._tx !== str) {
      el._tx = str;
      el.textContent = str;
    }
  }
  function clearGroup(g) {
    while (g.firstChild) g.removeChild(g.firstChild);
  }

  // Build one zipper tooth (stem + flange + rounded head + geometric +/- mark)
  function createTooth(parent, cx, yBase, val) {
    const g = mkEl('g', {}, parent);
    const tipY = yBase - val * STEM_H;
    const isUp = val > 0;

    // Flange bolted to rail
    const flangeY = isUp ? yBase - 7 : yBase - 1;
    const flange = mkEl(
      'rect',
      {
        x: cx - 16,
        y: flangeY,
        width: 32,
        height: 12,
        rx: 4,
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3',
        'stroke-linejoin': 'round',
      },
      g
    );

    // Stem neck
    const neckY = isUp ? tipY + 8 : yBase + 6;
    const neckH = Math.abs(isUp ? yBase - 4 - (tipY + 8) : tipY - 8 - (yBase + 6));
    const neck = mkEl(
      'rect',
      {
        x: cx - 8,
        y: neckY,
        width: 16,
        height: Math.max(8, neckH),
        rx: 2,
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3',
      },
      g
    );

    // Rounded tooth head stopping strictly at tipY
    const headY = isUp ? tipY : tipY - 16;
    const head = mkEl(
      'rect',
      {
        x: cx - 16,
        y: headY,
        width: 32,
        height: 16,
        rx: 6,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3.2',
        'stroke-linejoin': 'round',
      },
      g
    );

    // Geometric polarity symbol inside tooth head (+ or -)
    const symY = headY + 8;
    const symH = mkEl(
      'line',
      {
        x1: cx - 4.5,
        y1: symY,
        x2: cx + 4.5,
        y2: symY,
        stroke: 'var(--sk-card)',
        'stroke-width': '2.6',
        'stroke-linecap': 'round',
      },
      g
    );
    let symV = null;
    if (val > 0) {
      symV = mkEl(
        'line',
        {
          x1: cx,
          y1: symY - 4.5,
          x2: cx,
          y2: symY + 4.5,
          stroke: 'var(--sk-card)',
          'stroke-width': '2.6',
          'stroke-linecap': 'round',
        },
        g
      );
    }

    // Small rail mounting rivet
    const rivet = mkEl(
      'circle',
      {
        cx,
        cy: isUp ? yBase - 1 : yBase + 5,
        r: 2.6,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '1.8',
      },
      g
    );

    return { g, flange, neck, head, symH, symV, rivet, cx, val, symY };
  }

  // Build one chart/flying product tile (22 x 76 px, geometric +/- inside)
  function createTile(parent, x, prod) {
    const g = mkEl('g', {}, parent);
    const y = prod > 0 ? ZERO_Y - H_BAR : ZERO_Y;
    const cx = x + TILE_W / 2;
    const cy = y + H_BAR / 2;

    const rect = mkEl(
      'rect',
      {
        x,
        y,
        width: TILE_W,
        height: H_BAR,
        rx: 5,
        fill: prod > 0 ? 'var(--sk-blue-mid)' : 'var(--sk-pale-strong)',
        stroke: prod > 0 ? 'var(--sk-navy)' : 'var(--sk-blue-line)',
        'stroke-width': '2.8',
        'stroke-linejoin': 'round',
      },
      g
    );

    const symH = mkEl(
      'line',
      {
        x1: cx - 5,
        y1: cy,
        x2: cx + 5,
        y2: cy,
        stroke: prod > 0 ? 'var(--sk-card)' : 'var(--sk-navy)',
        'stroke-width': '2.8',
        'stroke-linecap': 'round',
      },
      g
    );
    const symV = mkEl(
      'line',
      {
        x1: cx,
        y1: cy - 5,
        x2: cx,
        y2: cy + 5,
        stroke: 'var(--sk-card)',
        'stroke-width': '2.8',
        'stroke-linecap': 'round',
        opacity: prod > 0 ? '1' : '0',
      },
      g
    );

    return { g, rect, symH, symV, x, y, cx, cy, prod };
  }

  function applyToothStyle(tooth, state) {
    // state: 'out' | 'ready' | 'match-active' | 'match-calm' | 'oppose-active'
    if (state === 'out') {
      setAttr(tooth.g, 'opacity', '0.52');
      setAttr(tooth.flange, 'fill', 'var(--sk-pale)');
      setAttr(tooth.flange, 'stroke', 'var(--sk-pale-border)');
      setAttr(tooth.neck, 'fill', 'var(--sk-pale)');
      setAttr(tooth.neck, 'stroke', 'var(--sk-pale-border)');
      setAttr(tooth.head, 'fill', 'var(--sk-pale)');
      setAttr(tooth.head, 'stroke', 'var(--sk-pale-border)');
      setAttr(tooth.symH, 'stroke', 'var(--sk-pale-border)');
      if (tooth.symV) setAttr(tooth.symV, 'stroke', 'var(--sk-pale-border)');
      setAttr(tooth.rivet, 'stroke', 'var(--sk-pale-border)');
    } else if (state === 'match-active') {
      setAttr(tooth.g, 'opacity', '1');
      setAttr(tooth.flange, 'fill', 'var(--sk-accent-soft)');
      setAttr(tooth.flange, 'stroke', 'var(--sk-navy)');
      setAttr(tooth.neck, 'fill', 'var(--sk-accent-soft)');
      setAttr(tooth.neck, 'stroke', 'var(--sk-navy)');
      setAttr(tooth.head, 'fill', 'var(--sk-accent)');
      setAttr(tooth.head, 'stroke', 'var(--sk-navy)');
      setAttr(tooth.symH, 'stroke', 'var(--sk-card)');
      if (tooth.symV) setAttr(tooth.symV, 'stroke', 'var(--sk-card)');
      setAttr(tooth.rivet, 'stroke', 'var(--sk-navy)');
    } else if (state === 'oppose-active') {
      setAttr(tooth.g, 'opacity', '1');
      setAttr(tooth.flange, 'fill', 'var(--sk-accent-soft)');
      setAttr(tooth.flange, 'stroke', 'var(--sk-accent)');
      setAttr(tooth.neck, 'fill', 'var(--sk-accent-soft)');
      setAttr(tooth.neck, 'stroke', 'var(--sk-accent)');
      setAttr(tooth.head, 'fill', 'var(--sk-accent-soft)');
      setAttr(tooth.head, 'stroke', 'var(--sk-accent)');
      setAttr(tooth.symH, 'stroke', 'var(--sk-accent)');
      if (tooth.symV) setAttr(tooth.symV, 'stroke', 'var(--sk-accent)');
      setAttr(tooth.rivet, 'stroke', 'var(--sk-accent)');
    } else {
      // 'ready' or 'match-calm'
      setAttr(tooth.g, 'opacity', '1');
      setAttr(tooth.flange, 'fill', 'var(--sk-pale-strong)');
      setAttr(tooth.flange, 'stroke', 'var(--sk-navy)');
      setAttr(tooth.neck, 'fill', 'var(--sk-pale-strong)');
      setAttr(tooth.neck, 'stroke', 'var(--sk-navy)');
      setAttr(tooth.head, 'fill', 'var(--sk-blue-mid)');
      setAttr(tooth.head, 'stroke', 'var(--sk-navy)');
      setAttr(tooth.symH, 'stroke', 'var(--sk-card)');
      if (tooth.symV) setAttr(tooth.symV, 'stroke', 'var(--sk-card)');
      setAttr(tooth.rivet, 'stroke', 'var(--sk-navy)');
    }
  }

  function applyTileStyle(tile, prod, active) {
    if (prod > 0) {
      setAttr(tile.rect, 'fill', active ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setAttr(tile.rect, 'stroke', 'var(--sk-navy)');
      setAttr(tile.symH, 'stroke', 'var(--sk-card)');
      setAttr(tile.symV, 'stroke', 'var(--sk-card)');
      setAttr(tile.symV, 'opacity', '1');
    } else {
      setAttr(tile.rect, 'fill', active ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
      setAttr(tile.rect, 'stroke', active ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
      setAttr(tile.symH, 'stroke', active ? 'var(--sk-accent)' : 'var(--sk-navy)');
      setAttr(tile.symV, 'opacity', '0');
    }
  }

  // Slide state & element references
  let refs = null;
  let activeStep = 1;
  let hasDrawn = false;
  let lastLag = 0;
  let lastDy = 0;
  let transActive = false;
  let transFromLag = 0;
  let transFromDy = 0;
  let selectedLag = null;
  let dragPointer = null;

  return {
    setup(api) {
      const root = api.slide;
      if (!root) return;

      const q = (suffix) => root.querySelector('#' + ID + '-' + suffix);

      const overlapBg = q('overlap-bg');
      const detentsG = q('detents');
      const trailG = q('trail-guides');
      const bridgesG = q('pair-bridges');
      const topStemsG = q('top-stems');
      const topTicksG = q('top-ticks');
      const bottomCarriage = q('bottom-carriage');
      const bottomStemsG = q('bottom-stems');
      const zipSlider = q('zip-slider');
      const overlapVal = q('overlap-value');
      const lagValue = q('lag-value');
      const svg = q('svg');

      this.dispose();
      const listeners = new AbortController();
      this.controlListeners = listeners;
      const options = { signal: listeners.signal };
      const selectLag = (value) => { selectedLag = clamp(value, 0, 4); };
      const moveSlider = (event) => {
        const point = new DOMPoint(event.clientX, event.clientY);
        const x = point.matrixTransform(svg.getScreenCTM().inverse()).x;
        const stops = LAG_STATS.map(({ lag }) => lag);
        const nearest = stops.reduce((best, lag) =>
          Math.abs(sliderX(lag) - x) < Math.abs(sliderX(best) - x) ? lag : best, 0);
        selectLag(nearest);
      };
      zipSlider.addEventListener('pointerdown', (event) => {
        if (activeStep !== 3 || event.button !== 0) return;
        dragPointer = event.pointerId;
        zipSlider.setPointerCapture(dragPointer);
        moveSlider(event);
      }, options);
      zipSlider.addEventListener('pointermove', (event) => {
        if (event.pointerId === dragPointer) moveSlider(event);
      }, options);
      zipSlider.addEventListener('lostpointercapture', () => { dragPointer = null; }, options);
      zipSlider.addEventListener('keydown', (event) => {
        if (activeStep !== 3) return;
        const current = selectedLag ?? Math.round(lastLag);
        const keyValues = { ArrowLeft: current - 1, ArrowDown: current - 1, ArrowRight: current + 1,
          ArrowUp: current + 1, Home: 0, End: 4 };
        if (!Object.hasOwn(keyValues, event.key)) return;
        event.preventDefault();
        event.stopPropagation();
        selectLag(keyValues[event.key]);
      }, options);
      const yTicksG = q('chart-yticks');
      const xTicksG = q('chart-xticks');
      const chartColsG = q('chart-cols');
      const chartResultsG = q('chart-results');
      const flyingG = q('flying-tiles');

      // Clear groups for safe re-initialization
      [detentsG, trailG, bridgesG, topStemsG, topTicksG, bottomStemsG, yTicksG, xTicksG, chartColsG, chartResultsG, flyingG].forEach(clearGroup);

      // 1. Guide bed slot detents (10 slots x=408..1596)
      const detents = [];
      for (let s = 0; s < 10; s++) {
        const sx = xSlot(s);
        const tick = mkEl(
          'rect',
          {
            x: sx - 3,
            y: 480,
            width: 6,
            height: 12,
            rx: 3,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-pale-border)',
            'stroke-width': '2',
          },
          detentsG
        );
        detents.push(tick);
      }

      // 2. Top sample index tick labels 1..6 (aligned with "Sample index" at y=346)
      const topTicks = [];
      for (let i = 0; i < N; i++) {
        const txt = mkEl(
          'text',
          {
            x: xSlot(i),
            y: 346,
            'text-anchor': 'middle',
            'font-family': 'inherit',
            'font-size': '40',
            'font-weight': '650',
            fill: 'var(--sk-navy)',
          },
          topTicksG
        );
        txt.textContent = String(i + 1);
        topTicks.push(txt);
      }

      // 3. Top and bottom stems (zipper teeth)
      const topStems = [];
      const bottomStems = [];
      for (let i = 0; i < N; i++) {
        topStems.push(createTooth(topStemsG, xSlot(i), Y_TOP0, DATA[i]));
        bottomStems.push(createTooth(bottomStemsG, xSlot(i), Y_BOT0, DATA[i]));
      }

      // 4. Trail guide curved paths (pool of 5)
      const trailPaths = [];
      for (let k = 0; k < 5; k++) {
        const p = mkEl(
          'path',
          {
            d: '',
            fill: 'none',
            stroke: 'var(--sk-pale-border)',
            'stroke-width': '2.4',
            'stroke-dasharray': '7 7',
            'stroke-linecap': 'round',
            opacity: '0',
          },
          trailG
        );
        trailPaths.push(p);
      }

      // 5. Pair bridges pool (max 5 active pairs for lag >= 1)
      const bridges = [];
      for (let k = 0; k < 5; k++) {
        const g = mkEl('g', { opacity: '0' }, bridgesG);

        // Match clasp motif (twin bars + rounded buckle + '+')
        const claspG = mkEl('g', { opacity: '0' }, g);
        const claspRodL = mkEl('line', { stroke: 'var(--sk-accent)', 'stroke-width': '3.2', 'stroke-linecap': 'round' }, claspG);
        const claspRodR = mkEl('line', { stroke: 'var(--sk-accent)', 'stroke-width': '3.2', 'stroke-linecap': 'round' }, claspG);
        const claspBox = mkEl(
          'rect',
          {
            width: 24,
            height: 20,
            rx: 6,
            fill: 'var(--sk-accent)',
            stroke: 'var(--sk-navy)',
            'stroke-width': '2.6',
          },
          claspG
        );
        const claspH = mkEl('line', { stroke: 'var(--sk-card)', 'stroke-width': '2.6', 'stroke-linecap': 'round' }, claspG);
        const claspV = mkEl('line', { stroke: 'var(--sk-card)', 'stroke-width': '2.6', 'stroke-linecap': 'round' }, claspG);

        // Oppose spring motif (zigzag coil + optional '-' badge on back-to-back spans)
        const springG = mkEl('g', { opacity: '0' }, g);
        const springPath = mkEl(
          'path',
          {
            d: '',
            fill: 'none',
            stroke: 'var(--sk-accent)',
            'stroke-width': '2.8',
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          },
          springG
        );
        const springBadge = mkEl(
          'rect',
          {
            width: 22,
            height: 18,
            rx: 5,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-accent)',
            'stroke-width': '2.6',
          },
          springG
        );
        const springMinus = mkEl('line', { stroke: 'var(--sk-accent)', 'stroke-width': '2.8', 'stroke-linecap': 'round' }, springG);

        bridges.push({
          g,
          claspG,
          claspRodL,
          claspRodR,
          claspBox,
          claspH,
          claspV,
          springG,
          springPath,
          springBadge,
          springMinus,
        });
      }

      // 6. Chart Y-ticks (+1, 0, -1)
      const yTickSpecs = [
        { label: '+1', y: Y_PLUS1 + 15 },
        { label: '0', y: ZERO_Y + 14 },
        { label: '\u22121', y: Y_MINUS1 + 14 },
      ];
      yTickSpecs.forEach((spec) => {
        const txt = mkEl(
          'text',
          {
            x: 212,
            y: spec.y,
            'text-anchor': 'end',
            'font-family': 'inherit',
            'font-size': '40',
            'font-weight': '650',
            fill: 'var(--sk-navy)',
          },
          yTicksG
        );
        txt.textContent = spec.label;
      });

      // 7. Chart X-ticks (lag 1..4) and columns + average cap lines + results
      const xTicks = [null];
      const cols = [null];
      const results = [null];

      for (let lag = 1; lag <= 4; lag++) {
        const st = LAG_STATS[lag];

        const xTxt = mkEl(
          'text',
          {
            x: st.colCX,
            y: 842,
            'text-anchor': 'middle',
            'font-family': 'inherit',
            'font-size': '40',
            'font-weight': '650',
            fill: 'var(--sk-navy)',
          },
          xTicksG
        );
        xTxt.textContent = String(lag);
        xTicks.push(xTxt);

        const colG = mkEl('g', {}, chartColsG);
        const tiles = [];
        for (let k = 0; k < st.count; k++) {
          const p = st.pairs[k];
          const tile = createTile(colG, p.tileX, p.prod);
          setAttr(tile.g, 'opacity', '0');
          tiles.push(tile);
        }

        // Average height bar line across the column
        const capY = yFromVal(st.avg);
        const capLine = mkEl(
          'line',
          {
            x1: st.leftX - 3,
            y1: capY,
            x2: st.rightX + 3,
            y2: capY,
            stroke: 'var(--sk-navy)',
            'stroke-width': '5',
            'stroke-linecap': 'round',
            opacity: '0',
          },
          colG
        );
        cols.push({ g: colG, tiles, capLine });

        // Calculated average readout ("–" until calculated)
        const resTxt = mkEl(
          'text',
          {
            x: st.colCX,
            y: RESULT_Y_TOP,
            'text-anchor': 'middle',
            'font-family': 'inherit',
            'font-size': '40',
            'font-weight': '650',
            fill: 'var(--sk-navy)',
            opacity: '0.42',
          },
          chartResultsG
        );
        resTxt.textContent = '\u2013';
        results.push(resTxt);
      }

      // 8. Flying product tile pool (5 reusable tiles centered on origin 0,0)
      const flyers = [];
      for (let k = 0; k < 5; k++) {
        const tile = createTile(flyingG, -TILE_W / 2, 1);
        // Re-center y vertically at -H_BAR/2..+H_BAR/2 so translate(x,y) places center cleanly
        setAttr(tile.rect, 'y', -H_BAR / 2);
        setAttr(tile.symH, 'x1', -5);
        setAttr(tile.symH, 'x2', 5);
        setAttr(tile.symH, 'y1', 0);
        setAttr(tile.symH, 'y2', 0);
        setAttr(tile.symV, 'x1', 0);
        setAttr(tile.symV, 'x2', 0);
        setAttr(tile.symV, 'y1', -5);
        setAttr(tile.symV, 'y2', 5);
        setAttr(tile.g, 'opacity', '0');
        flyers.push(tile);
      }

      refs = {
        overlapBg,
        detents,
        trailPaths,
        bridges,
        topTicks,
        topStems,
        bottomCarriage,
        bottomStems,
        zipSlider,
        overlapVal,
        lagValue,
        xTicks,
        cols,
        results,
        flyers,
      };

      activeStep = 1;
      hasDrawn = false;
      lastLag = 0;
      lastDy = 0;
      transActive = false;
      transFromLag = 0;
      transFromDy = 0;
    },

    step(n) {
      const clamped = clamp(Math.round(n || 1), 1, 3);
      if (clamped !== activeStep) {
        if (hasDrawn) {
          transActive = true;
          transFromLag = lastLag;
          transFromDy = lastDy;
        } else {
          transActive = false;
        }
        selectedLag = null;
        activeStep = clamped;
      }
    },

    draw(api, t) {
      if (!refs) return;

      const stepStart = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      const tau = Math.max(0, t - stepStart);

      // Default display parameters
      let lag = 0;
      let dyBot = 0;
      let settledLag = -1; // integer lag if carriage is seated
      let accentLag = 0; // lag highlighted in orange
      let showBridges = false;
      let activeBridgePulse = -1;
      let showTrailsLag = 0;
      let showTrailsOpacity = 0;
      let sliderPulledOffset = 0;

      // Per-column state: reveal (0..1 per tile), active flag, result progress (0..1), runningAvg override
      const colTilesReveal = [null, [], [], [], []];
      const colTilesActive = [null, [], [], [], []];
      const colCapFrac = [0, 0, 0, 0, 0];
      const colCapAvg = [0, -1, 1, -1, 1];
      const colCapActive = [false, false, false, false, false];
      const colResProg = [0, 0, 0, 0, 0];
      const colResText = [null, '\u2013', '\u2013', '\u2013', '\u2013'];
      const colResActive = [false, false, false, false, false];
      const colResInPos = [false, false, false, false, false];

      for (let L = 1; L <= 4; L++) {
        const cnt = LAG_STATS[L].count;
        for (let k = 0; k < cnt; k++) {
          colTilesReveal[L].push(0);
          colTilesActive[L].push(false);
        }
      }

      // Active flying tiles descriptors: { lag, k, u, prod }
      const flyingList = [];

      // -----------------------------------------------------------
      // STEP 1: Lag 0 -> 1 (opposes, 5 tiles) -> 2 (matches, 4 tiles, HOLD 3.25 s) -> return to 0
      // -----------------------------------------------------------
      if (activeStep === 1) {
        const pass = Math.floor(tau / CYCLE_1);
        const s = tau - pass * CYCLE_1;
        const fromBack = pass === 0 && transActive && transFromLag > 2.05;

        if (fromBack && s < 0.75) {
          const u = easeInOut(s / 0.75);
          lag = lerp(transFromLag, 1, u);
          dyBot = glideDy(transFromLag, 1, u);
          // Smoothly retract columns 3 and 4 from previous step
          const rFade = clamp(1 - s / 0.42, 0, 1);
          for (let L = 1; L <= 2; L++) {
            for (let k = 0; k < LAG_STATS[L].count; k++) colTilesReveal[L][k] = rFade;
            colCapFrac[L] = rFade;
            colResProg[L] = rFade;
            colResText[L] = formatSigned(LAG_STATS[L].avg);
            colResInPos[L] = true;
          }
          for (let L = 3; L <= 4; L++) {
            for (let k = 0; k < LAG_STATS[L].count; k++) colTilesReveal[L][k] = rFade;
            colCapFrac[L] = rFade;
            colResProg[L] = rFade;
            colResText[L] = formatSigned(LAG_STATS[L].avg);
            colResInPos[L] = true;
          }
        } else if (s < 0.25) {
          lag = 0;
          dyBot = settleDyOffset(0, s, t);
          settledLag = 0;
        } else if (s < 1.05) {
          const u = easeOutCubic((s - 0.25) / 0.8);
          lag = lerp(0, 1, u);
          dyBot = glideDy(0, 1, u);
        } else if (s < 3.35) {
          // Lag 1 active: opposes, 5 tiles fly down into col 1
          lag = 1;
          settledLag = 1;
          accentLag = 1;
          showBridges = true;
          dyBot = restDy(1) + settleDyOffset(1, s - 1.05, t);
          showTrailsLag = 1;
          showTrailsOpacity = clamp((s - 1.05) / 0.25, 0, 1) * (s > 3.0 ? clamp((3.35 - s) / 0.35, 0, 1) : 1);

          const st1 = LAG_STATS[1];
          let landed = 0;
          for (let k = 0; k < st1.count; k++) {
            const t0 = 1.12 + k * 0.14;
            const dur = 0.56;
            const u = (s - t0) / dur;
            if (u >= 0 && u < 1) {
              flyingList.push({ lag: 1, k, u: easeInOut(u), prod: st1.pairs[k].prod });
            } else if (u >= 1) {
              const post = s - (t0 + dur);
              colTilesReveal[1][k] = 1 + 0.12 * Math.exp(-12 * post) * Math.sin(26 * post);
              colTilesActive[1][k] = true;
              landed++;
            }
          }
          if (landed > 0) {
            colCapFrac[1] = landed / st1.count;
            colCapAvg[1] = st1.avg;
            colCapActive[1] = true;
          }
          if (s >= 2.2) {
            colResProg[1] = clamp((s - 2.2) / 0.28, 0, 1);
            colResText[1] = formatSigned(st1.avg);
            colResActive[1] = true;
          }
        } else if (s < 4.15) {
          // Slide lag 1 -> 2
          const u = easeInOut((s - 3.35) / 0.8);
          lag = lerp(1, 2, u);
          dyBot = glideDy(1, 2, u);
          // Col 1 stays completed, cools to calm blue
          const st1 = LAG_STATS[1];
          for (let k = 0; k < st1.count; k++) colTilesReveal[1][k] = 1;
          colCapFrac[1] = 1;
          colCapAvg[1] = st1.avg;
          colResProg[1] = 1;
          colResText[1] = formatSigned(st1.avg);
        } else if (s < 8.6) {
          // Lag 2 active: clicks closed like a zip, 4 tiles fly into col 2, then HOLD 3.25 s!
          lag = 2;
          settledLag = 2;
          accentLag = 2;
          showBridges = true;
          dyBot = restDy(2) + settleDyOffset(2, s - 4.15, t);
          if (s >= 5.35) {
            sliderPulledOffset = 1.1 * Math.sin(t * 2.5);
          }

          // Col 1 remains settled in calm textbook blue
          const st1 = LAG_STATS[1];
          for (let k = 0; k < st1.count; k++) colTilesReveal[1][k] = 1;
          colCapFrac[1] = 1;
          colCapAvg[1] = st1.avg;
          colResProg[1] = 1;
          colResText[1] = formatSigned(st1.avg);

          showTrailsLag = 2;
          showTrailsOpacity =
            s < 5.5
              ? clamp((s - 4.15) / 0.25, 0, 1) * 0.85
              : 0.28 + 0.12 * Math.sin(t * 2.4);

          const st2 = LAG_STATS[2];
          let landed = 0;
          for (let k = 0; k < st2.count; k++) {
            const t0 = 4.22 + k * 0.14;
            const dur = 0.56;
            const u = (s - t0) / dur;
            if (u >= 0 && u < 1) {
              flyingList.push({ lag: 2, k, u: easeInOut(u), prod: st2.pairs[k].prod });
            } else if (u >= 1) {
              const post = s - (t0 + dur);
              colTilesReveal[2][k] = 1 + 0.12 * Math.exp(-12 * post) * Math.sin(26 * post);
              colTilesActive[2][k] = true;
              landed++;
            }
          }
          if (landed > 0) {
            colCapFrac[2] = landed / st2.count;
            colCapAvg[2] = st2.avg;
            colCapActive[2] = true;
          }
          if (s >= 5.18) {
            colResProg[2] = clamp((s - 5.18) / 0.34, 0, 1);
            colResText[2] = formatSigned(st2.avg);
            colResActive[2] = true;
            colResInPos[2] = true;
          }
          // Subtle alive pulse across the 4 locked pairs during hold
          if (s >= 5.5) {
            activeBridgePulse = Math.floor(((s - 5.5) * 2.2) % st2.count);
          }
        } else {
          // Smooth unzip return 2 -> 0 while cols 1 & 2 retract neatly into zero line
          const u = easeInOut((s - 8.6) / (CYCLE_1 - 8.6));
          lag = lerp(2, 0, u);
          dyBot = glideDy(2, 0, u);
          const retract = clamp(1 - u * 1.35, 0, 1);
          for (let L = 1; L <= 2; L++) {
            const st = LAG_STATS[L];
            for (let k = 0; k < st.count; k++) colTilesReveal[L][k] = retract;
            colCapFrac[L] = retract;
            colCapAvg[L] = st.avg;
            colResProg[L] = retract;
            colResText[L] = retract > 0.08 ? formatSigned(st.avg) : '\u2013';
            colResInPos[L] = L === 2;
          }
        }

        // -----------------------------------------------------------
        // STEP 2: Cols 1 & 2 stay filled. Slide 2 -> 3 (3 tiles) -> 4 (2 tiles, HOLD 3.55 s) -> 2
        // -----------------------------------------------------------
      } else if (activeStep === 2) {
        const pass = Math.floor(tau / CYCLE_2);
        const s = tau - pass * CYCLE_2;
        const startLag = pass === 0 && transActive ? transFromLag : 2;

        // Cols 1 & 2 are always established in Step 2
        for (let L = 1; L <= 2; L++) {
          const st = LAG_STATS[L];
          const initFade = pass === 0 && L > Math.ceil(startLag) ? clamp(s / 0.35, 0, 1) : 1;
          for (let k = 0; k < st.count; k++) colTilesReveal[L][k] = initFade;
          colCapFrac[L] = initFade;
          colCapAvg[L] = st.avg;
          colResProg[L] = initFade;
          colResText[L] = initFade > 0.05 ? formatSigned(st.avg) : '\u2013';
          colResInPos[L] = true;
        }

        if (s < 0.85) {
          const u = easeInOut(s / 0.85);
          lag = lerp(startLag, 3, u);
          dyBot = pass === 0 && transActive ? lerp(transFromDy, glideDy(startLag, 3, u), Math.min(1, u * 1.6)) : glideDy(startLag, 3, u);
          // If stepping in from lag 4, retract col 4 smoothly
          if (pass === 0 && transActive && startLag > 3.2) {
            const rf = clamp(1 - s / 0.45, 0, 1);
            for (let k = 0; k < LAG_STATS[4].count; k++) colTilesReveal[4][k] = rf;
            colCapFrac[4] = rf;
            colResProg[4] = rf;
            colResText[4] = rf > 0.08 ? formatSigned(LAG_STATS[4].avg) : '\u2013';
            colResInPos[4] = true;
          }
        } else if (s < 2.85) {
          // Lag 3 active: opposing, 3 tiles fly down
          lag = 3;
          settledLag = 3;
          accentLag = 3;
          showBridges = true;
          dyBot = restDy(3) + settleDyOffset(3, s - 0.85, t);
          showTrailsLag = 3;
          showTrailsOpacity = clamp((s - 0.85) / 0.25, 0, 1) * (s > 2.55 ? clamp((2.85 - s) / 0.3, 0, 1) : 1);

          const st3 = LAG_STATS[3];
          let landed = 0;
          for (let k = 0; k < st3.count; k++) {
            const t0 = 0.9 + k * 0.14;
            const dur = 0.54;
            const u = (s - t0) / dur;
            if (u >= 0 && u < 1) {
              flyingList.push({ lag: 3, k, u: easeInOut(u), prod: st3.pairs[k].prod });
            } else if (u >= 1) {
              const post = s - (t0 + dur);
              colTilesReveal[3][k] = 1 + 0.12 * Math.exp(-12 * post) * Math.sin(26 * post);
              colTilesActive[3][k] = true;
              landed++;
            }
          }
          if (landed > 0) {
            colCapFrac[3] = landed / st3.count;
            colCapAvg[3] = st3.avg;
            colCapActive[3] = true;
          }
          if (s >= 1.72) {
            colResProg[3] = clamp((s - 1.72) / 0.28, 0, 1);
            colResText[3] = formatSigned(st3.avg);
            colResActive[3] = true;
          }
        } else if (s < 3.7) {
          // Slide lag 3 -> 4 (pull grip approaches right bumper)
          const u = easeInOut((s - 2.85) / 0.85);
          lag = lerp(3, 4, u);
          dyBot = glideDy(3, 4, u);
          const st3 = LAG_STATS[3];
          for (let k = 0; k < st3.count; k++) colTilesReveal[3][k] = 1;
          colCapFrac[3] = 1;
          colCapAvg[3] = st3.avg;
          colResProg[3] = 1;
          colResText[3] = formatSigned(st3.avg);
        } else if (s < 8.1) {
          // Lag 4 active: clicks closed, 2 tiles fly up, then HOLD 3.55 s!
          lag = 4;
          settledLag = 4;
          accentLag = 4;
          showBridges = true;
          dyBot = restDy(4) + settleDyOffset(4, s - 3.7, t);
          if (s >= 4.6) {
            sliderPulledOffset = 1.0 * Math.sin(t * 2.4);
          }

          const st3 = LAG_STATS[3];
          for (let k = 0; k < st3.count; k++) colTilesReveal[3][k] = 1;
          colCapFrac[3] = 1;
          colCapAvg[3] = st3.avg;
          colResProg[3] = 1;
          colResText[3] = formatSigned(st3.avg);

          showTrailsLag = 4;
          showTrailsOpacity =
            s < 4.7
              ? clamp((s - 3.7) / 0.25, 0, 1) * 0.85
              : 0.28 + 0.12 * Math.sin(t * 2.4);

          const st4 = LAG_STATS[4];
          let landed = 0;
          for (let k = 0; k < st4.count; k++) {
            const t0 = 3.74 + k * 0.15;
            const dur = 0.52;
            const u = (s - t0) / dur;
            if (u >= 0 && u < 1) {
              flyingList.push({ lag: 4, k, u: easeInOut(u), prod: st4.pairs[k].prod });
            } else if (u >= 1) {
              const post = s - (t0 + dur);
              colTilesReveal[4][k] = 1 + 0.12 * Math.exp(-12 * post) * Math.sin(26 * post);
              colTilesActive[4][k] = true;
              landed++;
            }
          }
          if (landed > 0) {
            colCapFrac[4] = landed / st4.count;
            colCapAvg[4] = st4.avg;
            colCapActive[4] = true;
          }
          if (s >= 4.44) {
            colResProg[4] = clamp((s - 4.44) / 0.34, 0, 1);
            colResText[4] = formatSigned(st4.avg);
            colResActive[4] = true;
            colResInPos[4] = true;
          }
          if (s >= 4.7) {
            activeBridgePulse = Math.floor(((s - 4.7) * 2.0) % st4.count);
          }
        } else {
          // Smooth return lag 4 -> 2 while cols 3 & 4 retract to zero line
          const u = easeInOut((s - 8.1) / (CYCLE_2 - 8.1));
          lag = lerp(4, 2, u);
          dyBot = glideDy(4, 2, u);
          const retract = clamp(1 - u * 1.35, 0, 1);
          for (let L = 3; L <= 4; L++) {
            const st = LAG_STATS[L];
            for (let k = 0; k < st.count; k++) colTilesReveal[L][k] = retract;
            colCapFrac[L] = retract;
            colCapAvg[L] = st.avg;
            colResProg[L] = retract;
            colResText[L] = retract > 0.08 ? formatSigned(st.avg) : '\u2013';
            colResInPos[L] = L === 4;
          }
        }

        // -----------------------------------------------------------
        // STEP 3: Full record replays lag 1 -> 2 -> 3 -> 4 updating running avg, then HOLDS at lag 2 (3.55 s)
        // -----------------------------------------------------------
      } else {
        const pass = Math.floor(tau / CYCLE_3);
        const s = tau - pass * CYCLE_3;
        const startLag = pass === 0 && transActive ? transFromLag : 2;

        // All 4 lag columns stay visible in Step 3
        for (let L = 1; L <= 4; L++) {
          const st = LAG_STATS[L];
          for (let k = 0; k < st.count; k++) colTilesReveal[L][k] = 1;
          colCapFrac[L] = 1;
          colCapAvg[L] = st.avg;
          colResProg[L] = 1;
          colResText[L] = formatSigned(st.avg);
          colResInPos[L] = true;
        }

        // Replay sequence timeline helper
        const replayWindow = (rLag, tStart, tEnd, stepGap, flyDur) => {
          lag = rLag;
          settledLag = rLag;
          accentLag = rLag;
          showBridges = true;
          dyBot = restDy(rLag) + settleDyOffset(rLag, s - tStart, t);
          showTrailsLag = rLag;
          showTrailsOpacity = 0.42;

          const st = LAG_STATS[rLag];
          let sumSeen = 0;
          let countSeen = 0;
          for (let k = 0; k < st.count; k++) {
            const t0 = tStart + 0.05 + k * stepGap;
            const u = (s - t0) / flyDur;
            if (u >= 0 && u < 1) {
              flyingList.push({ lag: rLag, k, u: easeInOut(u), prod: st.pairs[k].prod });
              activeBridgePulse = k;
            } else if (u >= 1) {
              colTilesActive[rLag][k] = true;
              const post = s - (t0 + flyDur);
              if (post < 0.25) {
                colTilesReveal[rLag][k] = 1 + 0.1 * Math.exp(-14 * post) * Math.sin(28 * post);
              }
              sumSeen += st.pairs[k].prod;
              countSeen++;
            } else {
              // Waiting to be replayed in this sweep: gently dim to show running buildup
              colTilesReveal[rLag][k] = 0.99;
              colTilesActive[rLag][k] = false;
            }
          }
          if (countSeen > 0) {
            colCapFrac[rLag] = countSeen / st.count;
            colCapAvg[rLag] = sumSeen / countSeen;
            colCapActive[rLag] = true;
            colResText[rLag] = formatSigned(sumSeen / countSeen);
            colResActive[rLag] = true;
          } else {
            colCapFrac[rLag] = 0;
            colResText[rLag] = '\u2013';
            colResActive[rLag] = false;
          }
        };

        if (s < 0.65) {
          const u = easeInOut(s / 0.65);
          lag = lerp(startLag, 1, u);
          dyBot = pass === 0 && transActive ? lerp(transFromDy, glideDy(startLag, 1, u), Math.min(1, u * 1.6)) : glideDy(startLag, 1, u);
        } else if (s < 1.8) {
          replayWindow(1, 0.65, 1.8, 0.15, 0.26);
        } else if (s < 2.3) {
          const u = easeInOut((s - 1.8) / 0.5);
          lag = lerp(1, 2, u);
          dyBot = glideDy(1, 2, u);
        } else if (s < 3.3) {
          replayWindow(2, 2.3, 3.3, 0.15, 0.25);
        } else if (s < 3.8) {
          const u = easeInOut((s - 3.3) / 0.5);
          lag = lerp(2, 3, u);
          dyBot = glideDy(2, 3, u);
        } else if (s < 4.6) {
          replayWindow(3, 3.8, 4.6, 0.15, 0.24);
        } else if (s < 5.1) {
          const u = easeInOut((s - 4.6) / 0.5);
          lag = lerp(3, 4, u);
          dyBot = glideDy(3, 4, u);
        } else if (s < 5.75) {
          replayWindow(4, 5.1, 5.75, 0.15, 0.23);
        } else if (s < 6.45) {
          const u = easeInOut((s - 5.75) / 0.7);
          lag = lerp(4, 2, u);
          dyBot = glideDy(4, 2, u);
        } else {
          // HOLD 3.55 s on lag 2 (the strongest positive peak at a nonzero lag: 4 supporting pairs)
          lag = 2;
          settledLag = 2;
          accentLag = 2;
          showBridges = true;
          dyBot = restDy(2) + settleDyOffset(2, s - 6.45, t);
          sliderPulledOffset = 1.1 * Math.sin(t * 2.5);
          showTrailsLag = 2;
          showTrailsOpacity = 0.28 + 0.14 * Math.sin(t * 2.6);

          const st2 = LAG_STATS[2];
          for (let k = 0; k < st2.count; k++) colTilesActive[2][k] = true;
          colCapActive[2] = true;
          colResActive[2] = true;
          activeBridgePulse = Math.floor(((s - 6.45) * 2.2) % st2.count);
        }
      }

      if (activeStep === 3 && selectedLag !== null) {
        lag = selectedLag;
        settledLag = selectedLag;
        dyBot = restDy(selectedLag);
        accentLag = selectedLag;
        showBridges = selectedLag > 0;
        activeBridgePulse = -1;
        showTrailsLag = selectedLag;
        showTrailsOpacity = 0.28;
        flyingList.length = 0;
        for (let L = 1; L <= 4; L++) {
          const detail = LAG_STATS[L];
          colTilesReveal[L].fill(1);
          colTilesActive[L].fill(L === selectedLag);
          colCapFrac[L] = 1;
          colCapAvg[L] = detail.avg;
          colCapActive[L] = L === selectedLag;
          colResProg[L] = 1;
          colResText[L] = formatSigned(detail.avg);
          colResActive[L] = L === selectedLag;
        }
      }

      // Clamp bottom carriage x safely inside bumper (max lag 4.0 -> pull-grip ends at x=1660 vs bumper 1664)
      lag = clamp(lag, 0, 4);
      lastLag = lag;
      lastDy = dyBot;
      hasDrawn = true;

      // -----------------------------------------------------------
      // APPLY DOM UPDATES (cached attributes)
      // -----------------------------------------------------------

      // 1. Bottom carriage & zip slider
      setAttr(
        refs.bottomCarriage,
        'transform',
        'translate(' + (lag * DX).toFixed(2) + ' ' + dyBot.toFixed(2) + ')'
      );
      setAttr(
        refs.zipSlider,
        'transform',
        'translate(' + (sliderX(lag) + sliderPulledOffset).toFixed(2) + ' ' + sliderY(dyBot).toFixed(2) + ')'
      );

      // 2. Overlap frame tracks left edge smoothly; right edge locked at 1102
      const ovX = OVERLAP_X0 + lag * DX;
      const ovW = OVERLAP_W0 - lag * DX;
      setAttr(refs.overlapBg, 'x', ovX.toFixed(1));
      setAttr(refs.overlapBg, 'width', ovW.toFixed(1));
      if (settledLag >= 1 && settledLag === accentLag) {
        setAttr(refs.overlapBg, 'stroke', 'var(--sk-accent)');
        setAttr(refs.overlapBg, 'stroke-width', '3.5');
        setAttr(refs.overlapBg, 'stroke-dasharray', settledLag % 2 === 0 ? 'none' : '10 8');
      } else {
        setAttr(refs.overlapBg, 'stroke', 'var(--sk-blue-line)');
        setAttr(refs.overlapBg, 'stroke-width', '3');
        setAttr(refs.overlapBg, 'stroke-dasharray', '10 8');
      }

      // 3. Overlap integer count readout ("–" while gliding between integer lags)
      const nearLag = Math.round(lag);
      const seated = Math.abs(lag - nearLag) < 0.01;
      const lagText = seated ? String(nearLag) : '\u2013';
      setText(refs.lagValue, lagText);
      setText(refs.overlapVal, seated ? String(LAG_STATS[nearLag].count) : '\u2013');
      setAttr(refs.zipSlider, 'aria-valuenow', nearLag);
      setAttr(refs.zipSlider, 'aria-disabled', activeStep !== 3);
      setAttr(refs.zipSlider, 'tabindex', activeStep === 3 ? 0 : -1);
      setAttr(refs.zipSlider, 'cursor', activeStep === 3 ? 'ew-resize' : 'default');

      // 4. Guide bed detents (highlight slots inside the active overlap)
      const ovLeftSlot = Math.ceil(lag - 0.15);
      for (let sIdx = 0; sIdx < 10; sIdx++) {
        const inOv = sIdx >= ovLeftSlot && sIdx < N;
        setAttr(
          refs.detents[sIdx],
          'fill',
          inOv && settledLag >= 1 ? (settledLag % 2 === 0 ? 'var(--sk-accent-soft)' : 'var(--sk-card)') : 'var(--sk-card)'
        );
        setAttr(
          refs.detents[sIdx],
          'stroke',
          inOv && settledLag >= 1 ? 'var(--sk-accent)' : 'var(--sk-pale-border)'
        );
      }

      // 5. Top sample index ticks 1..6 (dim out-of-overlap indices)
      for (let i = 0; i < N; i++) {
        const inOverlap = i >= lag - 0.25;
        setAttr(refs.topTicks[i], 'opacity', inOverlap ? '1' : '0.32');
      }

      // 6. Top and bottom zipper teeth colors
      const matchActive = settledLag >= 1 && settledLag % 2 === 0;
      const opposeActive = settledLag >= 1 && settledLag % 2 === 1;
      for (let i = 0; i < N; i++) {
        const topIn = i >= lag - 0.15;
        const botIn = i + lag <= N - 1 + 0.15;

        let tState = 'ready';
        if (!topIn) tState = 'out';
        else if (matchActive) tState = 'match-active';
        else if (opposeActive) tState = 'oppose-active';
        applyToothStyle(refs.topStems[i], tState);

        let bState = 'ready';
        if (!botIn) bState = 'out';
        else if (matchActive) bState = 'match-active';
        else if (opposeActive) bState = 'oppose-active';
        applyToothStyle(refs.bottomStems[i], bState);

        // Gentle vertical emphasis pulse on the single active pair tooth during wave/replay
        if (showBridges && settledLag >= 1 && activeBridgePulse >= 0) {
          const pulseTop = i === settledLag + activeBridgePulse;
          const pulseBot = i === activeBridgePulse;
          const boost = pulseTop ? (DATA[i] > 0 ? -1.8 : 1.8) : 0;
          const boostB = pulseBot ? (DATA[i] > 0 ? -1.8 : 1.8) : 0;
          setAttr(refs.topStems[i].g, 'transform', pulseTop ? 'translate(0 ' + boost.toFixed(1) + ')' : 'translate(0 0)');
          setAttr(refs.bottomStems[i].g, 'transform', pulseBot ? 'translate(0 ' + boostB.toFixed(1) + ')' : 'translate(0 0)');
        } else {
          setAttr(refs.topStems[i].g, 'transform', 'translate(0 0)');
          setAttr(refs.bottomStems[i].g, 'transform', 'translate(0 0)');
        }
      }

      // 7. Pair bridges (zip clasps for even match, repelling springs for odd oppose)
      if (showBridges && settledLag >= 1) {
        const st = LAG_STATS[settledLag];
        const isMatch = settledLag % 2 === 0;

        for (let k = 0; k < 5; k++) {
          const br = refs.bridges[k];
          if (k >= st.count) {
            setAttr(br.g, 'opacity', '0');
            continue;
          }
          const p = st.pairs[k];
          const isPulsed = k === activeBridgePulse;
          const x = p.slotX;
          const y1 = p.topVal > 0 ? 409 : 434;
          const y2 = (p.botVal > 0 ? 456 : 485) + dyBot;
          const yMid = (y1 + y2) / 2;

          setAttr(br.g, 'opacity', isPulsed ? '1' : '0.88');

          if (isMatch) {
            setAttr(br.claspG, 'opacity', '1');
            setAttr(br.springG, 'opacity', '0');

            setAttr(br.claspRodL, 'x1', x - 5);
            setAttr(br.claspRodL, 'x2', x - 5);
            setAttr(br.claspRodL, 'y1', y1.toFixed(1));
            setAttr(br.claspRodL, 'y2', y2.toFixed(1));

            setAttr(br.claspRodR, 'x1', x + 5);
            setAttr(br.claspRodR, 'x2', x + 5);
            setAttr(br.claspRodR, 'y1', y1.toFixed(1));
            setAttr(br.claspRodR, 'y2', y2.toFixed(1));

            const bw = isPulsed ? 28 : 24;
            const bh = isPulsed ? 22 : 20;
            setAttr(br.claspBox, 'x', (x - bw / 2).toFixed(1));
            setAttr(br.claspBox, 'y', (yMid - bh / 2).toFixed(1));
            setAttr(br.claspBox, 'width', bw);
            setAttr(br.claspBox, 'height', bh);

            setAttr(br.claspH, 'x1', x - 4.5);
            setAttr(br.claspH, 'x2', x + 4.5);
            setAttr(br.claspH, 'y1', yMid.toFixed(1));
            setAttr(br.claspH, 'y2', yMid.toFixed(1));
            setAttr(br.claspV, 'x1', x);
            setAttr(br.claspV, 'x2', x);
            setAttr(br.claspV, 'y1', (yMid - 4.5).toFixed(1));
            setAttr(br.claspV, 'y2', (yMid + 4.5).toFixed(1));
          } else {
            setAttr(br.claspG, 'opacity', '0');
            setAttr(br.springG, 'opacity', '1');
            const headOn = p.topVal < 0 && p.botVal > 0;
            const coils = headOn ? 4 : 6;
            const amp = headOn ? 10 : 8.5;
            setAttr(br.springPath, 'd', springPathD(x, y1, y2, coils, amp));
            setAttr(br.springPath, 'stroke-width', isPulsed ? '3.5' : '2.8');

            // Crisp '-' badge sitting on spring mid-point
            setAttr(br.springBadge, 'x', x - 11);
            setAttr(br.springBadge, 'y', (yMid - 9).toFixed(1));
            setAttr(br.springMinus, 'x1', x - 5);
            setAttr(br.springMinus, 'x2', x + 5);
            setAttr(br.springMinus, 'y1', yMid.toFixed(1));
            setAttr(br.springMinus, 'y2', yMid.toFixed(1));
          }
        }
      } else {
        for (let k = 0; k < 5; k++) setAttr(refs.bridges[k].g, 'opacity', '0');
      }

      // 8. Dashed curved trail guides linking overlap pairs to active chart column
      for (let k = 0; k < 5; k++) {
        const tp = refs.trailPaths[k];
        if (showTrailsLag >= 1 && showTrailsOpacity > 0.01 && k < LAG_STATS[showTrailsLag].count) {
          const curve = getPairCurve(showTrailsLag, k, dyBot);
          setAttr(tp, 'd', curvePathD(curve));
          setAttr(tp, 'stroke', k === activeBridgePulse ? 'var(--sk-accent)' : 'var(--sk-pale-border)');
          setAttr(
            tp,
            'opacity',
            (k === activeBridgePulse ? Math.min(1, showTrailsOpacity * 1.65) : showTrailsOpacity).toFixed(2)
          );
        } else {
          setAttr(tp, 'opacity', '0');
        }
      }

      // 9. Chart columns (tiles, average cap bar, x-tick highlight, result numbers)
      for (let L = 1; L <= 4; L++) {
        const st = LAG_STATS[L];
        const col = refs.cols[L];

        // X-tick highlight
        setAttr(
          refs.xTicks[L],
          'fill',
          L === accentLag ? 'var(--sk-accent)' : 'var(--sk-navy)'
        );

        // Tiles
        for (let k = 0; k < st.count; k++) {
          const tile = col.tiles[k];
          const rev = colTilesReveal[L][k];
          if (rev <= 0.01) {
            setAttr(tile.g, 'opacity', '0');
          } else {
            const isAct = colTilesActive[L][k];
            applyTileStyle(tile, tile.prod, isAct);
            const alpha = clamp(rev * 1.35, 0, 1);
            const scaleY = Math.max(0.01, rev);
            // Replay dim for unvisited tiles in Step 3
            const finalAlpha = !isAct && activeStep === 3 && L === accentLag && colResActive[L] ? 0.34 : alpha;
            setAttr(tile.g, 'opacity', finalAlpha.toFixed(2));
            setAttr(
              tile.g,
              'transform',
              'translate(0 ' + ZERO_Y + ') scale(1 ' + scaleY.toFixed(3) + ') translate(0 ' + -ZERO_Y + ')'
            );
          }
        }

        // Average height cap bar across filled portion of column
        const frac = colCapFrac[L];
        if (frac <= 0.01) {
          setAttr(col.capLine, 'opacity', '0');
        } else {
          const capEnd = st.leftX - 3 + (st.rightX - st.leftX + 6) * clamp(frac, 0, 1);
          const cy = yFromVal(colCapAvg[L]);
          setAttr(col.capLine, 'x1', (st.leftX - 3).toFixed(1));
          setAttr(col.capLine, 'x2', capEnd.toFixed(1));
          setAttr(col.capLine, 'y1', cy.toFixed(1));
          setAttr(col.capLine, 'y2', cy.toFixed(1));
          setAttr(col.capLine, 'stroke', colCapActive[L] ? 'var(--sk-accent)' : 'var(--sk-navy)');
          setAttr(col.capLine, 'opacity', clamp(frac * 1.5, 0, 1).toFixed(2));
        }

        // Result value readout ("–" until calculated)
        const rTxt = refs.results[L];
        const rp = colResProg[L];
        setText(rTxt, colResText[L]);
        if (rp <= 0.01) {
          setAttr(rTxt, 'y', RESULT_Y_TOP);
          setAttr(rTxt, 'fill', 'var(--sk-navy)');
          setAttr(rTxt, 'opacity', '0.4');
        } else {
          const targetY = st.avg > 0 ? RESULT_Y_BOT : RESULT_Y_TOP;
          const ry = colResInPos[L] ? targetY : lerp(RESULT_Y_TOP, targetY, easeOutCubic(rp));
          setAttr(rTxt, 'y', ry.toFixed(1));
          setAttr(rTxt, 'fill', colResActive[L] ? 'var(--sk-accent)' : 'var(--sk-navy)');
          setAttr(rTxt, 'opacity', clamp(0.45 + rp * 0.55, 0, 1).toFixed(2));
        }
      }

      // 10. Flying product tiles moving along exact Bezier pair curves
      for (let i = 0; i < 5; i++) {
        const fl = refs.flyers[i];
        if (i >= flyingList.length) {
          setAttr(fl.g, 'opacity', '0');
          continue;
        }
        const item = flyingList[i];
        const curve = getPairCurve(item.lag, item.k, dyBot);
        const pt = evalBezier(curve, item.u);
        const sc = item.u < 0.16 ? lerp(0.55, 1.14, item.u / 0.16) : lerp(1.14, 1.0, (item.u - 0.16) / 0.84);
        applyTileStyle(fl, item.prod, true);
        setAttr(fl.g, 'opacity', '1');
        setAttr(
          fl.g,
          'transform',
          'translate(' + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1) + ') scale(' + sc.toFixed(3) + ')'
        );
      }
    },

    dispose() {
      this.controlListeners?.abort();
      this.controlListeners = null;
      selectedLag = null;
      dragPointer = null;
      refs = null;
      hasDrawn = false;
      transActive = false;
    },
  };
})());

Scene.register('willison-definition', {
  setup(api) {
    this.dispose();
    if (!api || !api.slide) return;
    if (typeof Signals === 'undefined' || !Signals || !Array.isArray(Signals.S) || Signals.S.length < 2) {
      return;
    }

    const slide = api.slide;
    const prefix = 'willison-definition-';
    const q = (id) => slide.querySelector('#' + prefix + id);

    const gGrid = q('s-grid');
    const gXTicks = q('s-xticks');
    const gSegments = q('s-segments');
    const gStems = q('s-stems');
    const gJumpArcs = q('jump-arcs');
    const gDiffBars = q('diff-bars');
    const gDiffLabels = q('diff-labels');
    const gJumpFlying = q('jump-flying');

    const elRail = q('alignment-rail');
    const elCrossbar = q('crossbar');
    const elCrossbarAccent = q('crossbar-accent');
    const elBarRings = q('bar-rings');
    const elContactMark = q('contact-mark');
    const elBarPulse = q('bar-pulse');
    const elQualBadge = q('qual-badge');
    const elDropGuide = q('drop-guide');
    const elCounterLever = q('counter-lever');
    const elWampFlip = q('wamp-flip');
    const elWampValue = q('wamp-value');
    const elCountToken = q('count-token');

    if (
      !gGrid || !gXTicks || !gSegments || !gStems || !gJumpArcs ||
      !gDiffBars || !gDiffLabels || !gJumpFlying || !elRail ||
      !elCrossbar || !elCrossbarAccent || !elBarRings || !elContactMark ||
      !elBarPulse || !elQualBadge || !elDropGuide || !elCounterLever ||
      !elWampFlip || !elWampValue || !elCountToken
    ) {
      return;
    }

    const SVG_NS = 'http://www.w3.org/2000/svg';
    const el = (tag, attrs, parent) => {
      const node = document.createElementNS(SVG_NS, tag);
      if (attrs) {
        for (const k in attrs) {
          node.setAttribute(k, String(attrs[k]));
        }
      }
      if (parent) parent.appendChild(node);
      return node;
    };

    const clear = (node) => {
      while (node.firstChild) node.removeChild(node.firstChild);
    };

    [gGrid, gXTicks, gSegments, gStems, gJumpArcs, gDiffBars, gDiffLabels, gJumpFlying].forEach(clear);

    // Exact data and mapping functions (shared across stems, segments, rods, bars, ticks)
    const S = Signals.S;
    const THRESHOLD = 3;
    const Y_ZERO = 624;
    const PX_PER_UNIT = 46;
    const X_START = 287;
    const DX = 108;
    const PAD_START = 1008;
    const PAD_DX = 108;
    const BAR_W = 56;
    const MAX_VAL = Math.max(5, ...S);

    const mapX = (i) => X_START + i * DX;
    const mapPadX = (i) => PAD_START + i * PAD_DX;
    const mapY = (v) => Y_ZERO - v * PX_PER_UNIT;

    const diffs = [];
    for (let i = 0; i < S.length - 1; i++) {
      const v0 = S[i];
      const v1 = S[i + 1];
      const signed = v1 - v0;
      const abs = Math.abs(signed);
      diffs.push({
        i,
        v0,
        v1,
        signed,
        abs,
        h: abs * PX_PER_UNIT,
        qualifies: abs >= THRESHOLD,
      });
    }
    const wampCount = diffs.reduce((sum, d) => sum + (d.qualifies ? 1 : 0), 0);
    const qualIdx = diffs.findIndex((d) => d.qualifies);

    // Cubic Bezier control points for the drop-guide matching SVG path exactly:
    // M1426 474 C1468 398 1600 374 1663 434
    const DROP_P0 = { x: 1426, y: 474 };
    const DROP_P1 = { x: 1468, y: 398 };
    const DROP_P2 = { x: 1600, y: 374 };
    const DROP_P3 = { x: 1663, y: 434 };

    // 1. Subtle horizontal gridlines for integer values other than threshold (alignment rail sits at 3)
    for (let v = 1; v <= Math.floor(MAX_VAL); v++) {
      if (v === THRESHOLD) continue;
      const gy = mapY(v);
      el('line', {
        x1: 228,
        y1: gy,
        x2: 778,
        y2: gy,
        stroke: 'var(--sk-pale-strong)',
        'stroke-width': 2,
        'stroke-dasharray': '6 8',
        'stroke-linecap': 'round',
      }, gGrid);
    }

    // 2. X-axis ticks and 1-based sample indices on S trace
    for (let i = 0; i < S.length; i++) {
      const sx = mapX(i);
      el('line', {
        x1: sx,
        y1: Y_ZERO,
        x2: sx,
        y2: Y_ZERO + 9,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }, gXTicks);
      const tNode = el('text', {
        x: sx,
        y: 670,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-weight': 650,
        'font-size': 40,
        fill: 'var(--sk-navy)',
      }, gXTicks);
      tNode.textContent = String(i + 1);
    }

    // 3. Connecting segments and vertical |Δ| difference brackets
    const segRefs = [];
    for (let i = 0; i < diffs.length; i++) {
      const d = diffs[i];
      const x0 = mapX(i);
      const x1 = mapX(i + 1);
      const y0 = mapY(d.v0);
      const y1 = mapY(d.v1);

      const segGroup = el('g', { id: prefix + 'seg-' + i }, gSegments);
      const baseLine = el('line', {
        x1: x0,
        y1: y0,
        x2: x1,
        y2: y1,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 4,
        'stroke-linecap': 'round',
        opacity: 0,
      }, segGroup);

      const hiLine = el('line', {
        x1: x0,
        y1: y0,
        x2: x1,
        y2: y1,
        stroke: d.qualifies ? 'var(--sk-accent)' : 'var(--sk-blue-band)',
        'stroke-width': 6.5,
        'stroke-linecap': 'round',
        opacity: 0,
      }, segGroup);

      const bracketGroup = el('g', { opacity: 0 }, segGroup);
      const bColor = d.qualifies ? 'var(--sk-accent)' : 'var(--sk-blue-deep)';

      // Horizontal level reference from sample i to x of sample i+1
      el('line', {
        x1: x0,
        y1: y0,
        x2: x1,
        y2: y0,
        stroke: bColor,
        'stroke-width': 2.5,
        'stroke-dasharray': '6 6',
        'stroke-linecap': 'round',
      }, bracketGroup);

      // Vertical |Δ| rod spanning exact height |v1 - v0| * PX_PER_UNIT
      el('line', {
        x1: x1,
        y1: y0,
        x2: x1,
        y2: y1,
        stroke: bColor,
        'stroke-width': 8.5,
        'stroke-linecap': 'round',
      }, bracketGroup);

      // Bracket end ticks framing the exact step length
      el('line', {
        x1: x1 - 12,
        y1: y0,
        x2: x1 + 12,
        y2: y0,
        stroke: bColor,
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }, bracketGroup);
      el('line', {
        x1: x1 - 12,
        y1: y1,
        x2: x1 + 12,
        y2: y1,
        stroke: bColor,
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }, bracketGroup);

      segRefs.push({ baseLine, hiLine, bracketGroup });
    }

    // 4. Stems, dots, halos, and collision-free sample value plates
    // Label placements tuned to stay clear of p2 (y<=350), rail (486), segments, and Threshold 3 box (x>=784)
    const labelOffsets = [
      { dx: 0, dy: -34, anchor: 'middle' }, // S[0]=1 -> (287, 544)
      { dx: 0, dy: -34, anchor: 'middle' }, // S[1]=3 -> (395, 452)
      { dx: 26, dy: 44, anchor: 'start' },  // S[2]=2 -> (529, 576)
      { dx: -33, dy: 14, anchor: 'end' },   // S[3]=5 -> (578, 408)
      { dx: 0, dy: -34, anchor: 'middle' }, // S[4]=4 -> (719, 406)
    ];

    const stemRefs = [];
    for (let i = 0; i < S.length; i++) {
      const val = S[i];
      const sx = mapX(i);
      const sy = mapY(val);
      const off = labelOffsets[i] || { dx: 0, dy: -34, anchor: 'middle' };

      const g = el('g', { id: prefix + 'stem-' + i }, gStems);
      const stemLine = el('line', {
        x1: sx,
        y1: Y_ZERO,
        x2: sx,
        y2: Y_ZERO,
        stroke: 'var(--sk-navy)',
        'stroke-width': 4,
        'stroke-linecap': 'round',
      }, g);

      const halo = el('circle', {
        cx: sx,
        cy: sy,
        r: 16,
        fill: 'none',
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': 3.5,
        opacity: 0,
      }, g);

      const dot = el('circle', {
        cx: sx,
        cy: Y_ZERO,
        r: 10.5,
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 4,
      }, g);

      const lx = sx + off.dx;
      const ly = sy + off.dy;
      let plateX = lx - 19;
      if (off.anchor === 'start') plateX = lx - 5;
      else if (off.anchor === 'end') plateX = lx - 33;

      const labelG = el('g', { opacity: 0 }, g);
      el('rect', {
        x: plateX,
        y: ly - 33,
        width: 38,
        height: 38,
        rx: 7,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-strong)',
        'stroke-width': 1.5,
      }, labelG);

      const valText = el('text', {
        x: lx,
        y: ly,
        'text-anchor': off.anchor,
        'font-family': 'inherit',
        'font-weight': 650,
        'font-size': 40,
        fill: 'var(--sk-navy)',
      }, labelG);
      valText.textContent = String(val);

      stemRefs.push({ sx, sy, stemLine, halo, dot, labelG });
    }

    // 5. Cubic Bezier flight arcs (clear of Threshold 3 box, Qualifying step badge, and crossbar)
    const flightCurves = diffs.map((d, i) => {
      const xStart = mapX(i + 1);
      const yStart = (mapY(d.v0) + mapY(d.v1)) / 2;
      const xEnd = mapPadX(i);
      const yEnd = 612;

      const p1x = i === 0 ? 490 : i === 1 ? 575 : i === 2 ? 650 : 728;
      const p1y = i === 0 ? 588 : i === 1 ? 582 : i === 2 ? 566 : 534;
      const p2x = i === 0 ? 820 : i === 1 ? 910 : i === 2 ? 980 : 1030;
      const p2y = i === 0 ? 594 : i === 1 ? 596 : i === 2 ? 586 : 578;

      return {
        p0: { x: xStart, y: yStart },
        p1: { x: p1x, y: p1y },
        p2: { x: p2x, y: p2y },
        p3: { x: xEnd, y: yEnd },
      };
    });

    const arcRefs = [];
    for (let i = 0; i < diffs.length; i++) {
      const c = flightCurves[i];
      const dStr =
        'M' + c.p0.x + ' ' + c.p0.y +
        ' C' + c.p1.x + ' ' + c.p1.y +
        ' ' + c.p2.x + ' ' + c.p2.y +
        ' ' + c.p3.x + ' ' + c.p3.y;

      const path = el('path', {
        d: dStr,
        fill: 'none',
        stroke: diffs[i].qualifies ? 'var(--sk-accent)' : 'var(--sk-blue-line)',
        'stroke-width': 3,
        'stroke-dasharray': '8 8',
        'stroke-linecap': 'round',
        opacity: 0,
      }, gJumpArcs);

      arcRefs.push(path);
    }

    // 6. Rigid flying measuring rods (exact length |Δ| * PX_PER_UNIT carried from trace to pad)
    const flyingRefs = [];
    for (let i = 0; i < diffs.length; i++) {
      const d = diffs[i];
      const halfH = d.h / 2;
      const rodG = el('g', { opacity: 0 }, gJumpFlying);

      el('rect', {
        x: -8,
        y: -halfH,
        width: 16,
        height: d.h,
        rx: 5,
        fill: d.qualifies ? 'var(--sk-accent)' : 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3,
        'stroke-linejoin': 'round',
      }, rodG);

      // End caliper ticks reinforcing exact transported length
      el('line', {
        x1: -12,
        y1: -halfH,
        x2: 12,
        y2: -halfH,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }, rodG);
      el('line', {
        x1: -12,
        y1: halfH,
        x2: 12,
        y2: halfH,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }, rodG);

      // Internal 1 m/s² unit notch(es) so student sees units travel intact
      for (let u = 1; u < d.abs; u++) {
        const ny = halfH - u * PX_PER_UNIT;
        el('line', {
          x1: -6,
          y1: ny,
          x2: 6,
          y2: ny,
          stroke: 'var(--sk-card)',
          'stroke-width': 2.5,
          'stroke-linecap': 'round',
        }, rodG);
      }

      flyingRefs.push(rodG);
    }

    // 7. Difference bars rising from takeoff pads inside exact 56 px lanes
    const barRefs = [];
    for (let i = 0; i < diffs.length; i++) {
      const d = diffs[i];
      const px = mapPadX(i);
      const left = px - BAR_W / 2;

      const g = el('g', { id: prefix + 'bar-' + i, opacity: 0 }, gDiffBars);

      // Blue flat two-tone column body
      const blueBase = el('rect', {
        x: left,
        y: Y_ZERO,
        width: BAR_W,
        height: 0,
        rx: 4,
        fill: 'var(--sk-blue-mid)',
      }, g);
      const blueShade = el('rect', {
        x: left + 36,
        y: Y_ZERO,
        width: 20,
        height: 0,
        rx: 3,
        fill: 'var(--sk-blue-band)',
      }, g);

      // Orange qualifying overlay group (fades in smoothly upon touching threshold rail)
      const orangeGroup = el('g', { opacity: 0 }, g);
      const orangeBase = el('rect', {
        x: left,
        y: Y_ZERO,
        width: BAR_W,
        height: 0,
        rx: 4,
        fill: 'var(--sk-accent)',
      }, orangeGroup);

      // Top crown plate (separate flat tone + two tiny bolts)
      const crownG = el('g', { transform: 'translate(' + px + ' ' + Y_ZERO + ')', opacity: 0 }, g);
      const crownRect = el('rect', {
        x: -(BAR_W / 2 - 2),
        y: 1.5,
        width: BAR_W - 4,
        height: 9,
        rx: 2,
        fill: 'var(--sk-pale-strong)',
      }, crownG);
      el('circle', { cx: -16, cy: 6, r: 1.8, fill: 'var(--sk-navy)' }, crownG);
      el('circle', { cx: 16, cy: 6, r: 1.8, fill: 'var(--sk-navy)' }, crownG);

      // Crisp 1 m/s² internal tick dividers matching stand ticks (578, 532)
      const dividers = [];
      for (let u = 1; u < d.abs; u++) {
        const uy = Y_ZERO - u * PX_PER_UNIT;
        const div = el('line', {
          x1: left + 6,
          y1: uy,
          x2: left + BAR_W - 6,
          y2: uy,
          stroke: 'var(--sk-card)',
          'stroke-width': 2.5,
          'stroke-linecap': 'round',
          opacity: 0,
        }, g);
        dividers.push({ unit: u, el: div });
      }

      // Single continuous crisp navy outline on top
      const outline = el('rect', {
        x: left,
        y: Y_ZERO,
        width: BAR_W,
        height: 0,
        rx: 4,
        fill: 'none',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linejoin': 'round',
      }, g);

      barRefs.push({
        px,
        g,
        blueBase,
        blueShade,
        orangeGroup,
        orangeBase,
        crownG,
        crownRect,
        dividers,
        outline,
      });
    }

    // 8. Numeric difference labels below takeoff pads
    const diffLabelRefs = [];
    for (let i = 0; i < diffs.length; i++) {
      const px = mapPadX(i);
      const tNode = el('text', {
        x: px,
        y: 670,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-weight': 650,
        'font-size': 40,
        fill: 'var(--sk-navy)',
        opacity: 0,
      }, gDiffLabels);
      tNode.textContent = String(diffs[i].abs);
      diffLabelRefs.push(tNode);
    }

    // Initial hidden states for overlays that enter on Step 2+
    const ringPaths = Array.prototype.slice.call(elBarRings.querySelectorAll('path'));
    elQualBadge.setAttribute('opacity', '0');
    elCrossbarAccent.setAttribute('opacity', '0');
    elBarRings.setAttribute('opacity', '0');
    elContactMark.setAttribute('opacity', '0');
    elBarPulse.setAttribute('opacity', '0');
    elCountToken.setAttribute('opacity', '0');
    elWampFlip.setAttribute('opacity', '0');
    elWampValue.textContent = '–';

    this._ready = true;
    this._step = 1;
    this._stepStartPending = false;
    this._fallbackStart = 0;
    this._cache = new WeakMap();
    this._data = { S, diffs, wampCount, qualIdx, mapX, mapPadX, mapY, Y_ZERO, PX_PER_UNIT, DROP_P0, DROP_P1, DROP_P2, DROP_P3, flightCurves };
    this._refs = {
      elRail,
      elCrossbar,
      elCrossbarAccent,
      elBarRings,
      ringPaths,
      elContactMark,
      elBarPulse,
      elQualBadge,
      elDropGuide,
      elCounterLever,
      elWampFlip,
      elWampValue,
      elCountToken,
      segRefs,
      stemRefs,
      arcRefs,
      flyingRefs,
      barRefs,
      diffLabelRefs,
    };
  },

  step(n, api) {
    if (!this._ready) return;
    const clamped = Math.max(1, Math.min(3, n | 0));
    this._step = clamped;
    if (!api || typeof api.stepStarted !== 'number') {
      this._stepStartPending = true;
    }
  },

  draw(api, t) {
    if (!this._ready || !this._refs || !this._data) return;

    if (this._stepStartPending) {
      this._fallbackStart = t;
      this._stepStartPending = false;
    }

    const startT = api && typeof api.stepStarted === 'number' ? api.stepStarted : this._fallbackStart;
    const tau = Math.max(0, t - startT);
    const step = this._step;
    const D = this._data;
    const R = this._refs;
    const cache = this._cache;

    const setAttr = (node, name, val) => {
      let rec = cache.get(node);
      if (!rec) {
        rec = Object.create(null);
        cache.set(node, rec);
      }
      const sVal = String(val);
      if (rec[name] !== sVal) {
        rec[name] = sVal;
        node.setAttribute(name, sVal);
      }
    };

    const setText = (node, str) => {
      if (node.textContent !== str) node.textContent = str;
    };

    const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
    const seg = (x, a, b) => clamp((x - a) / (b - a), 0, 1);
    const lerp = (a, b, u) => a + (b - a) * u;
    const easeOutCubic = (u) => 1 - Math.pow(1 - u, 3);
    const easeInOutCubic = (u) => (u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2);
    const easeOutBackGentle = (u) => {
      // Gentle elastic overshoot strictly kept small for non-qualifying bars
      const c1 = 0.72;
      const c3 = c1 + 1;
      return 1 + c3 * Math.pow(u - 1, 3) + c1 * Math.pow(u - 1, 2);
    };
    const evalCubic = (p0, p1, p2, p3, u) => {
      const m = 1 - u;
      const m2 = m * m;
      const u2 = u * u;
      return {
        x: m2 * m * p0.x + 3 * m2 * u * p1.x + 3 * m * u2 * p2.x + u2 * u * p3.x,
        y: m2 * m * p0.y + 3 * m2 * u * p1.y + 3 * m * u2 * p2.y + u2 * u * p3.y,
      };
    };
    const dampedRing = (dt, freq, decay) => (dt > 0 ? Math.exp(-decay * dt) * Math.sin(freq * dt) : 0);
    const f = (n) => n.toFixed(2);

    // Continuous alive motion on alignment rail dashes (never stops, even during holds)
    const railSpeed = step === 3 ? 28 : 20;
    setAttr(R.elRail, 'stroke-dashoffset', f(-t * railSpeed));

    // Step-specific cycle schedule (6–10 s cycles, hold >= 2.5 s)
    let cycle, loop, ct;
    let beatStart, rodDur, riseDur, holdEnd;
    let impactT = -1;
    let pulseStart = -1, pulseEnd = -1;
    let tokenStart = -1, tokenArcEnd = -1, tokenDropEnd = -1;
    let leverStart = -1;
    let flipStart = -1, flipMid = -1, flipEnd = -1;

    if (step === 1) {
      cycle = 8.4;
      loop = Math.floor(tau / cycle);
      ct = tau - loop * cycle;
      beatStart = [0.55, 1.60, 2.65, 3.70];
      rodDur = 0.42;
      riseDur = 0.40;
      holdEnd = 7.90;
      impactT = beatStart[D.qualIdx] + 0.38 + riseDur;
    } else if (step === 2) {
      cycle = 9.2;
      loop = Math.floor(tau / cycle);
      ct = tau - loop * cycle;
      beatStart = [0.20, 1.05, 1.95, 3.18];
      rodDur = 0.48;
      riseDur = 0.44;
      holdEnd = 8.55;
      impactT = beatStart[D.qualIdx] + 0.73 + riseDur; // ~3.12 s
      pulseStart = impactT;
      pulseEnd = impactT + 0.60;
      tokenStart = Math.max(impactT + 0.58, beatStart.at(-1) + 0.48 + 0.39);
      tokenArcEnd = tokenStart + 0.74;
      tokenDropEnd = tokenArcEnd + 0.22;
      leverStart = tokenDropEnd - 0.06;
      flipStart = tokenDropEnd - 0.04;
      flipMid = flipStart + 0.12;
      flipEnd = flipMid + 0.20;
    } else {
      cycle = 9.6;
      loop = Math.floor(tau / cycle);
      ct = tau - loop * cycle;
      beatStart = [0.20, 1.00, 1.90, 3.58];
      rodDur = 0.50;
      riseDur = 0.77; // deliberate slow climb on qualifying tie
      holdEnd = 8.95;
      impactT = 3.52;
      pulseStart = impactT;
      pulseEnd = impactT + 0.56;
      tokenStart = impactT + 0.54;
      tokenArcEnd = tokenStart + 0.72;
      tokenDropEnd = tokenArcEnd + 0.20;
      leverStart = tokenDropEnd - 0.06;
      flipStart = tokenDropEnd - 0.04;
      flipMid = flipStart + 0.12;
      flipEnd = flipMid + 0.20;
    }

    const retractU = ct > holdEnd ? easeInOutCubic(seg(ct, holdEnd, cycle)) : 0;

    // 1. Stems & trace S (all 5 readings visible within 0.40 s of opening)
    const activeStemAlpha = new Array(D.S.length).fill(0);
    const activeStemIsQual = new Array(D.S.length).fill(false);

    // Determine active segment emphasis during sweep
    for (let i = 0; i < D.diffs.length; i++) {
      const bs = beatStart[i];
      const d = D.diffs[i];
      const curRodDur = step === 2 && d.qualifies ? 0.52 : step === 3 && d.qualifies ? 0.55 : rodDur;
      const curRiseStart = bs + (d.qualifies && step >= 2 ? 0.73 : rodDur - 0.04);
      const curRiseDur = step === 1 ? 0.40 : d.qualifies && step === 3 ? 0.77 : d.qualifies && step === 2 ? 0.44 : 0.38;
      const be = curRiseStart + curRiseDur;

      let beatFocus = 0;
      if (ct >= bs && ct <= be + 0.22) {
        const fadeIn = easeOutCubic(seg(ct, bs, bs + 0.14));
        const fadeOut = 1 - easeInOutCubic(seg(ct, be, be + 0.22));
        beatFocus = Math.min(fadeIn, fadeOut);
      }

      // Keep subtle lingering link on qualifying step during the hold
      let holdEcho = 0;
      if (d.qualifies && ct > be && ct <= holdEnd + 0.2) {
        const pulse = 0.55 + 0.20 * Math.sin(t * 2.8);
        holdEcho = (step >= 2 ? pulse : 0.42 + 0.12 * Math.sin(t * 2.2)) * (1 - retractU);
      }
      const focus = Math.max(beatFocus, holdEcho);

      if (focus > activeStemAlpha[i]) {
        activeStemAlpha[i] = focus;
        activeStemIsQual[i] = d.qualifies;
      }
      if (focus > activeStemAlpha[i + 1]) {
        activeStemAlpha[i + 1] = focus;
        activeStemIsQual[i + 1] = d.qualifies;
      }

      // Trace base segment visibility (swift left-to-right arrival on first opening <0.45 s)
      const isInitialOpen = step === 1 && loop === 0 && tau < 0.48;
      const segOpen = isInitialOpen ? easeOutCubic(seg(tau, 0.10 + i * 0.06, 0.24 + i * 0.06)) : 1;
      const sr = R.segRefs[i];
      setAttr(sr.baseLine, 'opacity', f(segOpen));
      const qualified = d.qualifies && (step >= 2 || (impactT > 0 && tau >= impactT));
      setAttr(sr.baseLine, 'stroke', qualified ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
      setAttr(sr.baseLine, 'stroke-width', qualified ? 6.5 : 4);
      setAttr(sr.hiLine, 'opacity', f(focus));
      setAttr(sr.hiLine, 'stroke', d.qualifies ? 'var(--sk-accent)' : 'var(--sk-blue-band)');
      setAttr(sr.bracketGroup, 'opacity', f(Math.max(beatFocus, holdEcho * (d.qualifies ? 0.95 : 0))));
    }

    for (let i = 0; i < R.stemRefs.length; i++) {
      const s = R.stemRefs[i];
      const isInitialOpen = step === 1 && loop === 0 && tau < 0.48;
      const openU = isInitialOpen ? easeOutCubic(seg(tau, i * 0.04, 0.22 + i * 0.04)) : 1;
      const curY = lerp(D.Y_ZERO, s.sy, openU);
      setAttr(s.stemLine, 'y2', f(curY));
      setAttr(s.dot, 'cy', f(curY));
      setAttr(s.labelG, 'opacity', f(clamp((openU - 0.35) / 0.65, 0, 1)));

      const act = activeStemAlpha[i];
      const isQual = activeStemIsQual[i];
      setAttr(s.dot, 'fill', act > 0.25 && isQual ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setAttr(s.halo, 'stroke', isQual ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      setAttr(s.halo, 'opacity', f(act * 0.72));
      setAttr(s.halo, 'r', f(15 + 4.5 * (0.5 + 0.5 * Math.sin(t * 4.5 + i * 0.7))));
    }

    // 2. Flying measuring rods, dashed arcs, rising columns, and labels
    for (let i = 0; i < D.diffs.length; i++) {
      const d = D.diffs[i];
      const bs = beatStart[i];
      const c = D.flightCurves[i];

      let rodLaunch, curRodDur, curRiseStart, curRiseDur;
      if (step === 1) {
        rodLaunch = bs + 0.10;
        curRodDur = rodDur;
        curRiseStart = bs + 0.48;
        curRiseDur = riseDur;
      } else if (step === 2) {
        if (d.qualifies) {
          rodLaunch = bs + 0.25;
          curRodDur = 0.52;
          curRiseStart = bs + 0.73; // 2.68
          curRiseDur = 0.44;        // lands at 3.12
        } else if (i === D.diffs.length - 1) {
          rodLaunch = bs + 0.10;
          curRodDur = 0.42;
          curRiseStart = bs + 0.48;
          curRiseDur = 0.39;
        } else {
          rodLaunch = bs + 0.08;
          curRodDur = 0.40;
          curRiseStart = bs + 0.44;
          curRiseDur = 0.38;
        }
      } else {
        if (d.qualifies) {
          rodLaunch = bs + 0.35;
          curRodDur = 0.55;
          curRiseStart = bs + 0.85; // 2.75
          curRiseDur = 0.77;        // lands flush at 3.52
        } else {
          rodLaunch = bs + 0.08;
          curRodDur = 0.42;
          curRiseStart = bs + 0.46;
          curRiseDur = 0.38;
        }
      }

      // Dashed flight guide arc visibility & subtle flow
      const arcFadeIn = easeOutCubic(seg(ct, rodLaunch - 0.08, rodLaunch + 0.15));
      const arcFadeOut = ct > curRiseStart + curRiseDur + 0.3
        ? (d.qualifies && ct <= holdEnd ? 0.28 + 0.08 * Math.sin(t * 2.2) : 0.14 * (1 - retractU))
        : 0.78 * arcFadeIn;
      const arcOp = ct < rodLaunch - 0.08 ? 0 : (ct <= curRiseStart + curRiseDur + 0.3 ? arcFadeIn * 0.78 : arcFadeOut);
      setAttr(R.arcRefs[i], 'opacity', f(arcOp * (1 - retractU)));
      setAttr(R.arcRefs[i], 'stroke-dashoffset', f(-t * (d.qualifies ? 26 : 18)));

      // Flying measuring rod rigid transport: vertical on trace -> horizontal glide -> pad handoff
      const rodNode = R.flyingRefs[i];
      if (ct >= rodLaunch && ct <= rodLaunch + curRodDur + 0.06) {
        const u = seg(ct, rodLaunch, rodLaunch + curRodDur);
        const ue = easeInOutCubic(u);
        const pt = evalCubic(c.p0, c.p1, c.p2, c.p3, ue);
        const rotU = easeOutCubic(seg(u, 0.0, 0.36));
        const rotDeg = 90 * rotU;
        const fadeIn = seg(u, 0.0, 0.08);
        const fadeOut = 1 - seg(u, 0.84, 1.0);
        setAttr(rodNode, 'opacity', f(Math.min(fadeIn, fadeOut)));
        setAttr(
          rodNode,
          'transform',
          'translate(' + f(pt.x) + ' ' + f(pt.y) + ') rotate(' + f(rotDeg) + ')'
        );
      } else {
        setAttr(rodNode, 'opacity', '0');
      }

      // Difference bar rising vertically from takeoff pad at Y_ZERO = 624
      const br = R.barRefs[i];
      let barFrac = 0;
      if (ct >= curRiseStart) {
        const ur = seg(ct, curRiseStart, curRiseStart + curRiseDur);
        if (d.qualifies) {
          if (step === 3) {
            // Deliberate slow tie check: swift to 92%, steady crawl into exact 100% contact at y=486
            if (ur < 0.61) {
              barFrac = 0.92 * easeOutCubic(ur / 0.61);
            } else {
              barFrac = lerp(0.92, 1.0, easeInOutCubic((ur - 0.61) / 0.39));
            }
          } else {
            // Strictly capped at 1.0 so equality kiss never pokes through crossbar at 486
            barFrac = easeOutCubic(ur);
          }
        } else {
          barFrac = easeOutBackGentle(ur);
        }
      }
      barFrac = Math.max(0, barFrac * (1 - retractU));

      const barH = d.h * barFrac;
      const barTop = D.Y_ZERO - barH;
      const barVis = barH > 1.2 ? 1 : 0;

      setAttr(br.g, 'opacity', barVis);
      setAttr(br.blueBase, 'y', f(barTop));
      setAttr(br.blueBase, 'height', f(Math.max(0, barH)));
      setAttr(br.blueShade, 'y', f(barTop));
      setAttr(br.blueShade, 'height', f(Math.max(0, barH)));
      setAttr(br.orangeBase, 'y', f(barTop));
      setAttr(br.orangeBase, 'height', f(Math.max(0, barH)));
      setAttr(br.outline, 'y', f(barTop));
      setAttr(br.outline, 'height', f(Math.max(0, barH)));
      setAttr(br.crownG, 'transform', 'translate(' + br.px + ' ' + f(barTop) + ')');
      setAttr(br.crownG, 'opacity', f(clamp((barH - 14) / 10, 0, 1)));

      // Smoothly transition qualifying bar orange on arrival/touch
      let orangeOp = 0;
      if (d.qualifies && ct >= curRiseStart + curRiseDur * 0.72) {
        const touchRamp = step === 1 ? 0.92 : 1.0;
        orangeOp = touchRamp * easeOutCubic(seg(ct, curRiseStart + curRiseDur * 0.72, curRiseStart + curRiseDur + 0.08)) * (1 - retractU);
      }
      setAttr(br.orangeGroup, 'opacity', f(orangeOp));
      setAttr(br.crownRect, 'fill', orangeOp > 0.45 ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');

      // Reveal internal 1 m/s² dividers as bar grows past each unit tick
      for (let k = 0; k < br.dividers.length; k++) {
        const div = br.dividers[k];
        const op = clamp((barH - (div.unit * D.PX_PER_UNIT + 8)) / 10, 0, 1);
        setAttr(div.el, 'opacity', f(op));
      }

      // Difference numeric label below pad
      let lblOp = 0;
      if (ct >= curRiseStart + 0.08) {
        lblOp = easeOutCubic(seg(ct, curRiseStart + 0.08, curRiseStart + 0.34));
      }
      if (retractU > 0) {
        lblOp = Math.max(0.18, lblOp * (1 - retractU * 0.82));
      }
      setAttr(R.diffLabelRefs[i], 'opacity', f(lblOp));
    }

    // 3. Crossbar ringing, alignment rail tie highlight, contact mark, sound rings, and qual badge
    const hitActive = impactT > 0 && ct >= impactT;
    const dtHit = hitActive ? ct - impactT : -1;

    if (step === 1) {
      // Restrained Step 1: subtle touch indicator only; reserve ringing/badge/count for Steps 2 & 3
      const touchOp = hitActive ? easeOutCubic(seg(dtHit, 0, 0.14)) * (1 - retractU) : 0;
      const touchBreath = 0.62 + 0.18 * Math.sin(t * 3.0);
      setAttr(R.elCrossbar, 'transform', 'translate(0 0)');
      setAttr(R.elCrossbarAccent, 'opacity', f(touchOp * 0.28));
      setAttr(R.elContactMark, 'opacity', f(touchOp * touchBreath));
      setAttr(R.elContactMark, 'transform', 'translate(0 0)');
      setAttr(R.elBarRings, 'opacity', '0');
      setAttr(R.elBarPulse, 'opacity', '0');
      setAttr(R.elQualBadge, 'opacity', '0');
      setAttr(R.elRail, 'stroke', 'var(--sk-blue-line)');
      setAttr(R.elRail, 'stroke-width', '2.5');
      setAttr(R.elDropGuide, 'stroke', 'var(--sk-pale-border)');
      setAttr(R.elDropGuide, 'opacity', '0.45');
      setAttr(R.elDropGuide, 'stroke-dashoffset', f(-t * 10));
    } else {
      // Steps 2 & 3: full crossbar ring, pulse wave along rail, sound ripples, and qualifying badge
      const vibAmp = step === 3 ? 4.2 : 3.6;
      const rotAmp = step === 3 ? 0.52 : 0.44;
      const ringEnv = hitActive && dtHit < 1.6 ? 1 : 0;
      const dy = ringEnv * vibAmp * dampedRing(dtHit, 28, 3.8);
      const deg = ringEnv * rotAmp * dampedRing(dtHit + 0.02, 23, 3.6);
      setAttr(R.elCrossbar, 'transform', 'translate(0 ' + f(dy) + ') rotate(' + f(deg) + ' 1170 480)');

      const accentBurst = hitActive
        ? lerp(0.95, 0.55 + 0.10 * Math.sin(t * 2.8), easeOutCubic(seg(dtHit, 0.05, 0.70))) * (1 - retractU)
        : 0;
      setAttr(R.elCrossbarAccent, 'opacity', f(accentBurst));

      const contactOp = hitActive ? easeOutCubic(seg(dtHit, 0, 0.08)) * (1 - retractU) : 0;
      setAttr(R.elContactMark, 'opacity', f(contactOp));
      setAttr(R.elContactMark, 'transform', 'translate(0 ' + f(dy * 0.65) + ')');

      // Staggered breathing sound-wave rings above crossbar
      const ringMaster = hitActive ? easeOutCubic(seg(dtHit, 0, 0.12)) * (1 - retractU) : 0;
      const ringWave = 0.5 + 0.5 * Math.sin(t * 4.2);
      const ringScale = 0.94 + 0.10 * Math.sin(t * 4.2 - 0.6);
      setAttr(R.elBarRings, 'opacity', f(ringMaster * (dtHit < 0.7 ? 0.98 : 0.72)));
      setAttr(
        R.elBarRings,
        'transform',
        'translate(1224 475) scale(' + f(ringScale) + ') translate(-1224 -475)'
      );
      if (R.ringPaths.length === 4) {
        const innerOp = f(0.55 + 0.45 * ringWave);
        const outerOp = f(0.45 + 0.55 * (1 - ringWave));
        setAttr(R.ringPaths[0], 'opacity', innerOp);
        setAttr(R.ringPaths[2], 'opacity', innerOp);
        setAttr(R.ringPaths[1], 'opacity', outerOp);
        setAttr(R.ringPaths[3], 'opacity', outerOp);
      }

      // Highlight alignment rail in Step 3 as the bar approaches and meets 3 m/s²
      if (step === 3 && ct >= beatStart[D.qualIdx] && ct <= holdEnd) {
        const railOn = easeOutCubic(seg(ct, beatStart[D.qualIdx], beatStart[D.qualIdx] + 0.35)) * (1 - retractU);
        setAttr(R.elRail, 'stroke', railOn > 0.35 ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        setAttr(R.elRail, 'stroke-width', f(lerp(2.5, 4.0, railOn)));
      } else {
        setAttr(R.elRail, 'stroke', 'var(--sk-blue-line)');
        setAttr(R.elRail, 'stroke-width', '2.5');
      }

      // Qualifying step badge pops in cleanly above crossbar
      const badgeBase = step === 3 || loop > 0 ? 1 : 0;
      const badgeOp = hitActive
        ? Math.max(badgeBase, easeOutCubic(seg(dtHit, 0.04, 0.38)) * (1 - retractU * 0.72))
        : badgeBase;
      const badgeShift = hitActive ? 10 * (1 - easeOutCubic(seg(dtHit, 0.04, 0.38))) : 0;
      setAttr(R.elQualBadge, 'opacity', f(badgeOp));
      setAttr(R.elQualBadge, 'transform', 'translate(0 ' + f(badgeShift) + ')');

      // Pulse travelling along crossbar from contact (1224, 480) to right cap (1426, 474)
      if (ct >= pulseStart && ct <= pulseEnd + 0.08) {
        const up = seg(ct, pulseStart, pulseEnd);
        const burstEnd = 0.24;
        if (up < burstEnd) {
          const bu = up / burstEnd;
          const sc = lerp(0.8, 2.1, easeOutCubic(bu));
          setAttr(R.elBarPulse, 'opacity', f(0.95));
          setAttr(
            R.elBarPulse,
            'transform',
            'translate(1224 480) scale(' + f(sc) + ') translate(-1224 -480)'
          );
        } else {
          const gu = easeInOutCubic(seg(up, burstEnd, 1.0));
          const tx = lerp(0, 202, gu);
          const ty = lerp(0, -6, gu);
          const sc = lerp(1.35, 1.05, gu);
          const fadeOut = 1 - seg(ct, pulseEnd - 0.04, pulseEnd + 0.08);
          setAttr(R.elBarPulse, 'opacity', f(fadeOut));
          setAttr(
            R.elBarPulse,
            'transform',
            'translate(' + f(tx) + ' ' + f(ty) + ') translate(1224 480) scale(' + f(sc) + ') translate(-1224 -480)'
          );
        }
      } else {
        setAttr(R.elBarPulse, 'opacity', '0');
      }

      // Drop guide flows brightly while token travels, then softly during hold
      const guideActive = ct >= tokenStart - 0.2 && ct <= tokenDropEnd + 0.4;
      setAttr(R.elDropGuide, 'stroke', guideActive || (hitActive && ct <= holdEnd) ? 'var(--sk-accent)' : 'var(--sk-pale-border)');
      setAttr(R.elDropGuide, 'opacity', f(guideActive ? 0.95 : hitActive && ct <= holdEnd ? 0.65 * (1 - retractU * 0.4) : 0.45));
      setAttr(R.elDropGuide, 'stroke-dashoffset', f(-t * (guideActive ? 54 : 18)));
    }

    // 4. Traveling count token along exact cubic Bezier into counter funnel
    if (step >= 2 && ct >= tokenStart && ct <= tokenDropEnd) {
      if (ct <= tokenArcEnd) {
        const u = easeInOutCubic(seg(ct, tokenStart, tokenArcEnd));
        const pt = evalCubic(D.DROP_P0, D.DROP_P1, D.DROP_P2, D.DROP_P3, u);
        const popIn = easeOutCubic(seg(ct, tokenStart, tokenStart + 0.14));
        const sc = lerp(0.55, 1.0, popIn);
        setAttr(R.elCountToken, 'opacity', f(popIn));
        setAttr(R.elCountToken, 'transform', 'translate(' + f(pt.x) + ' ' + f(pt.y) + ') scale(' + f(sc) + ')');
      } else {
        const ud = seg(ct, tokenArcEnd, tokenDropEnd);
        const yDrop = lerp(D.DROP_P3.y, 466, ud * ud);
        const sc = lerp(1.0, 0.50, ud);
        const fadeOut = 1 - seg(ud, 0.25, 1.0);
        setAttr(R.elCountToken, 'opacity', f(fadeOut));
        setAttr(R.elCountToken, 'transform', 'translate(' + D.DROP_P3.x + ' ' + f(yDrop) + ') scale(' + f(sc) + ')');
      }
    } else {
      setAttr(R.elCountToken, 'opacity', '0');
    }

    // 5. Mechanical counter lever, warm flash, and split-flap WAMP result
    if (step === 1) {
      setAttr(R.elCounterLever, 'transform', 'rotate(0 1792 562)');
      setAttr(R.elWampFlip, 'opacity', '0');
      setAttr(R.elWampValue, 'transform', 'translate(0 0)');
      setText(R.elWampValue, '–');
    } else {
      let leverDeg = 0;
      if (ct >= leverStart && ct <= leverStart + 0.85) {
        const dl = ct - leverStart;
        leverDeg = 32 * Math.exp(-5.0 * dl) * Math.sin(15 * dl);
      }
      setAttr(R.elCounterLever, 'transform', 'rotate(' + f(leverDeg) + ' 1792 562)');

      const hasResultAlready = step === 3 || loop >= 1;
      let displayText = hasResultAlready ? String(D.wampCount) : '–';
      let sy = 1;
      let flipOp = hasResultAlready ? 0.22 * (1 - retractU * 0.45) : 0;

      if (ct >= flipStart && ct <= flipEnd) {
        if (!hasResultAlready) {
          if (ct < flipMid) {
            const uf = seg(ct, flipStart, flipMid);
            sy = lerp(1.0, 0.06, uf * uf);
            displayText = '–';
          } else {
            const uf = seg(ct, flipMid, flipEnd);
            sy = lerp(0.06, 1.0, easeOutCubic(uf));
            displayText = String(D.wampCount);
          }
          flipOp = lerp(0.88, 0.28, seg(ct, flipStart, flipEnd + 0.35));
        } else {
          // Confirmation pulse on repeat sweeps without hiding the finished result
          const uc = seg(ct, flipStart, flipEnd);
          sy = 1 - 0.32 * Math.sin(uc * Math.PI);
          flipOp = lerp(0.75, 0.24, uc);
          displayText = String(D.wampCount);
        }
      } else if (ct > flipEnd) {
        displayText = String(D.wampCount);
        const settleU = seg(ct, flipEnd, flipEnd + 0.55);
        flipOp = lerp(0.55, 0.20, settleU) * (1 - retractU * 0.35);
      }

      setText(R.elWampValue, displayText);
      setAttr(R.elWampFlip, 'opacity', f(flipOp));
      setAttr(
        R.elWampValue,
        'transform',
        'translate(1663 562) scale(1 ' + f(sy) + ') translate(-1663 -562)'
      );
    }
  },

  dispose() {
    this._ready = false;
    this._refs = null;
    this._data = null;
    this._cache = null;
    this._step = 1;
    this._stepStartPending = false;
  },
});

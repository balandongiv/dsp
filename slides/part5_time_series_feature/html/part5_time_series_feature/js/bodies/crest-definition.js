Scene.register('crest-definition', {
  _state: null,

  setup(api) {
    this.dispose();

    const slide = api && api.slide;
    if (!slide) return;
    const svg = slide.querySelector('#crest-definition-svg');
    if (!svg) return;

    const SVG_NS = 'http://www.w3.org/2000/svg';
    const Y_ZERO = 476;
    const Y_SCALE = 36;
    const STEP_X = 36;
    const X_PAD = 24;
    const PLOT_W = 300;
    const NUM_SLOTS = 9;
    const BEAT_DUR = 0.50;
    const START_BEAT = 1.2;
    const CYCLE_DUR = 9.0;
    const ROLLER_R = 6.5;

    const attrCache = new WeakMap();
    function setAttr(el, name, val) {
      if (!el) return;
      const s = String(val);
      let m = attrCache.get(el);
      if (!m) {
        m = Object.create(null);
        attrCache.set(el, m);
      }
      if (m[name] === s) return;
      m[name] = s;
      el.setAttribute(name, s);
    }
    function setText(el, val) {
      if (!el) return;
      const s = String(val);
      if (el.textContent !== s) el.textContent = s;
    }
    function numAttr(el, name, fallback) {
      if (!el) return fallback;
      const v = parseFloat(el.getAttribute(name));
      return Number.isFinite(v) ? v : fallback;
    }
    function svgEl(tag, attrs, parent) {
      const el = document.createElementNS(SVG_NS, tag);
      if (attrs) {
        for (const k of Object.keys(attrs)) {
          setAttr(el, k, attrs[k]);
        }
      }
      if (parent) parent.appendChild(el);
      return el;
    }

    // Without Signals, do not invent fallback data; show dash results and exit cleanly.
    const hasSignals =
      typeof Signals !== 'undefined' &&
      Signals !== null &&
      Array.isArray(Signals.A) &&
      Array.isArray(Signals.B) &&
      Signals.A.length > 0 &&
      Signals.B.length > 0;

    if (!hasSignals) {
      setText(svg.querySelector('#crest-definition-a-res'), '–');
      setText(svg.querySelector('#crest-definition-b-res'), '–');
      this._state = { hasSignals: false };
      return;
    }

    function computeStats(arr) {
      let peak = 0;
      let sumSq = 0;
      for (let i = 0; i < arr.length; i++) {
        const v = arr[i];
        const a = Math.abs(v);
        if (a > peak) peak = a;
        sumSq += v * v;
      }
      const rms = Math.sqrt(sumSq / arr.length);
      const crest = rms > 0 ? peak / rms : 0;
      return { peak, rms, crest, len: arr.length };
    }

    const statsA = computeStats(Signals.A);
    const statsB = computeStats(Signals.B);
    const maxOverallPeak = Math.max(statsA.peak, statsB.peak);

    // Ensure <defs> exists for dynamic block extrusion clipPaths.
    let defs = svg.querySelector('defs');
    if (!defs) {
      defs = svgEl('defs', {}, svg);
    }

    // Dynamic animation overlay group (kept tidy and removed in dispose).
    const overlays = svg.querySelector('#crest-definition-travelers');
    const animLayer = svgEl('g', { id: 'crest-definition-anim-layer' }, overlays);
    const createdDefs = [];

    const shaftRotor = svg.querySelector('#crest-definition-shaft-rotor');
    const driveBeltGroup = svg.querySelector('#crest-definition-drive-belt');
    const beltLines = driveBeltGroup ? driveBeltGroup.querySelectorAll('line') : [];
    const driveBeltDash = beltLines.length > 1 ? beltLines[1] : null;

    function setupSide(key, data, stats, defaults) {
      const prefix = '#crest-definition-' + key + '-';
      const ticksGroup = svg.querySelector(prefix + 'sample-ticks');
      const stemsGroup = svg.querySelector(prefix + 'stems');
      const rollerL = svg.querySelector(prefix + 'roller-l');
      const rollerR = svg.querySelector(prefix + 'roller-r');
      const rmsGuide = svg.querySelector(prefix + 'rms-guide');
      const peakGuide = svg.querySelector(prefix + 'peak-guide');
      const negPeakGuide = svg.querySelector(prefix + 'neg-peak-guide');
      const peakBarGroup = svg.querySelector(prefix + 'peak-bar');
      const block1 = svg.querySelector(prefix + 'block-1');
      const block2 = svg.querySelector(prefix + 'block-2');
      const block2Used = svg.querySelector(prefix + 'block-2-used');
      const block2Unused = svg.querySelector(prefix + 'block-2-unused');
      const block2Cutline = svg.querySelector(prefix + 'block-2-cutline');
      const numEl = svg.querySelector(prefix + 'num');
      const denEl = svg.querySelector(prefix + 'den');
      const fracBar = svg.querySelector(prefix + 'frac-bar');
      const eqEl = svg.querySelector(prefix + 'eq');
      const resEl = svg.querySelector(prefix + 'res');
      const cancelUnits = svg.querySelector(prefix + 'cancel-units');

      // Read real geometry from the DOM with mirrored defaults as fallback.
      const peakBarRect = peakBarGroup ? peakBarGroup.querySelector('rect') : null;
      const peakBarLines = peakBarGroup ? peakBarGroup.querySelectorAll('line') : [];
      const peakBarX = numAttr(peakBarRect, 'x', defaults.peakBarX);
      const peakBarW = numAttr(peakBarRect, 'width', defaults.peakBarW);
      const peakBarCenterX = peakBarX + peakBarW * 0.5;

      const b1Rect = block1 ? block1.querySelector('rect') : null;
      const blockX = numAttr(b1Rect, 'x', defaults.blockX);
      const blockW = numAttr(b1Rect, 'width', defaults.blockW);
      const blockCenterX = blockX + blockW * 0.5;
      const blockRight = blockX + blockW + 10;

      const rollerLC = rollerL ? rollerL.querySelector('circle') : null;
      const rollerRC = rollerR ? rollerR.querySelector('circle') : null;
      const rollerLCx = numAttr(rollerLC, 'cx', defaults.rollerLCx);
      const rollerLCy = numAttr(rollerLC, 'cy', 646);
      const rollerRCx = numAttr(rollerRC, 'cx', defaults.rollerRCx);
      const rollerRCy = numAttr(rollerRC, 'cy', 646);

      const numX = numAttr(numEl, 'x', defaults.fracCenterX);
      const numY = numAttr(numEl, 'y', 382);
      const denX = numAttr(denEl, 'x', defaults.fracCenterX);
      const denY = numAttr(denEl, 'y', 458);
      const fracBarX1 = defaults.fracBarX1;
      const fracBarX2 = defaults.fracBarX2;
      const fracBarY = numAttr(fracBar, 'y1', 404);
      const resX = numAttr(resEl, 'x', defaults.resX);
      const resY = numAttr(resEl, 'y', 540);
      const fracCenterX = (fracBarX1 + fracBarX2) * 0.5;

      // Cancel unit lines & lengths
      const cancelLines = [];
      if (cancelUnits) {
        const lines = cancelUnits.querySelectorAll('line');
        for (let i = 0; i < lines.length; i++) {
          const ln = lines[i];
          const lx1 = numAttr(ln, 'x1', 0);
          const ly1 = numAttr(ln, 'y1', 0);
          const lx2 = numAttr(ln, 'x2', 0);
          const ly2 = numAttr(ln, 'y2', 0);
          const len = Math.max(1, Math.hypot(lx2 - lx1, ly2 - ly1));
          setAttr(ln, 'stroke-dasharray', len.toFixed(1));
          setAttr(ln, 'stroke-dashoffset', len.toFixed(1));
          cancelLines.push({ el: ln, len });
        }
      }

      // Clip path above y = 404 so RMS block 2 extrudes cleanly out of block 1.
      const rmsY = Y_ZERO - stats.rms * Y_SCALE;
      const b2ClipId = 'crest-definition-' + key + '-b2-clip';
      const b2Clip = svgEl('clipPath', { id: b2ClipId }, defs);
      svgEl('rect', { x: blockX - 16, y: rmsY - 82, width: blockW + 32, height: 84 }, b2Clip);
      createdDefs.push(b2Clip);

      const b2ExtrudeTarget = block2Used || block2;
      const origB2Clip = b2ExtrudeTarget ? b2ExtrudeTarget.getAttribute('clip-path') : null;
      if (b2ExtrudeTarget) {
        setAttr(b2ExtrudeTarget, 'clip-path', 'url(#' + b2ClipId + ')');
      }

      const b2OuterRect = block2Used
        ? block2Used.querySelector('rect')
        : block2
          ? block2.querySelector('rect')
          : null;
      const b1OuterRect = b1Rect;

      // Sync static calculated strings directly from Signals.
      const peakStr = stats.peak.toFixed(2);
      const rmsStr = stats.rms.toFixed(2);
      const crestStr = stats.crest.toFixed(2);
      setText(numEl, peakStr);
      setText(denEl, rmsStr);
      setText(resEl, '–');

      // Populate 8 stationary beat sample ticks along bottom border and faint zero ticks.
      if (ticksGroup) {
        ticksGroup.replaceChildren();
        for (let i = 0; i < stats.len; i++) {
          const tx = defaults.ox + X_PAD + i * STEP_X;
          svgEl(
            'line',
            {
              x1: tx.toFixed(1),
              y1: 628,
              x2: tx.toFixed(1),
              y2: 636,
              stroke: 'var(--sk-navy)',
              'stroke-width': 2.4,
              'stroke-linecap': 'round',
            },
            ticksGroup
          );
          svgEl(
            'line',
            {
              x1: tx.toFixed(1),
              y1: Y_ZERO - 4,
              x2: tx.toFixed(1),
              y2: Y_ZERO + 4,
              stroke: 'var(--sk-blue-line)',
              'stroke-width': 1.8,
              'stroke-linecap': 'round',
              opacity: 0.45,
            },
            ticksGroup
          );
        }
      }

      // Populate 9 seamless scrolling stem slots inside the clipped stems group.
      const slots = [];
      if (stemsGroup) {
        stemsGroup.replaceChildren();
        for (let j = 0; j < NUM_SLOTS; j++) {
          const g = svgEl('g', { transform: 'translate(0 0)', opacity: 0 }, stemsGroup);
          const line = svgEl(
            'line',
            {
              x1: 0,
              y1: Y_ZERO,
              x2: 0,
              y2: Y_ZERO,
              stroke: 'var(--sk-blue-mid)',
              'stroke-width': 6,
              'stroke-linecap': 'round',
            },
            g
          );
          const dot = svgEl(
            'circle',
            {
              cx: 0,
              cy: Y_ZERO,
              r: 8,
              fill: 'var(--sk-blue-mid)',
              stroke: 'var(--sk-navy)',
              'stroke-width': 3,
            },
            g
          );
          slots.push({ g, line, dot, prevIdx: -1, prevVis: -1, prevAccent: -1 });
        }
      }

      // Per-side dynamic overlay elements inside animLayer.
      const passClipGroup = svgEl(
        'g',
        { 'clip-path': 'url(#crest-definition-' + key + '-plot-clip)' },
        animLayer
      );
      const passTrail = svgEl(
        'rect',
        {
          x: defaults.ox - 24,
          y: 318,
          width: 24,
          height: 316,
          fill: 'var(--sk-accent-soft)',
          opacity: 0,
        },
        passClipGroup
      );
      const passLine = svgEl(
        'rect',
        {
          x: defaults.ox,
          y: 318,
          width: 4,
          height: 316,
          rx: 2,
          fill: 'var(--sk-accent)',
          opacity: 0,
        },
        passClipGroup
      );

      const windowHighlight = svgEl(
        'rect',
        {
          x: defaults.ox,
          y: 316,
          width: PLOT_W,
          height: 320,
          rx: 6,
          fill: 'none',
          stroke: 'var(--sk-accent)',
          'stroke-width': 5,
          opacity: 0,
        },
        animLayer
      );

      // Step 3 excess-above-RMS fill inside the Peak bar (flat tone, no outer stroke overlap).
      const excessBand = svgEl(
        'rect',
        {
          x: (peakBarX + 2).toFixed(1),
          y: rmsY.toFixed(1),
          width: (peakBarW - 4).toFixed(1),
          height: 0,
          fill: key === 'b' ? 'var(--sk-accent)' : 'var(--sk-blue-band)',
          opacity: 0,
        },
        animLayer
      );
      const rmsDatumTick = svgEl(
        'line',
        {
          x1: peakBarX.toFixed(1),
          y1: rmsY.toFixed(1),
          x2: (peakBarX + peakBarW).toFixed(1),
          y2: rmsY.toFixed(1),
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.6,
          'stroke-dasharray': '5 4',
          opacity: 0,
        },
        animLayer
      );

      // Step 3 vertical caliper riser just left of the Peak bar.
      const riserX = peakBarX - 15;
      const riserLine = svgEl(
        'line',
        {
          x1: riserX.toFixed(1),
          y1: Y_ZERO,
          x2: riserX.toFixed(1),
          y2: Y_ZERO,
          stroke: key === 'b' ? 'var(--sk-accent)' : 'var(--sk-blue-band)',
          'stroke-width': 3.5,
          'stroke-linecap': 'round',
          opacity: 0,
        },
        animLayer
      );
      const riserDot = svgEl(
        'circle',
        {
          cx: riserX.toFixed(1),
          cy: Y_ZERO,
          r: 6,
          fill: key === 'b' ? 'var(--sk-accent)' : 'var(--sk-blue-band)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.2,
          opacity: 0,
        },
        animLayer
      );

      // Step 2 dashed trail for quotient traveling back beside the window.
      const qHomeX = resX + 46;
      const qHomeY = resY + 45;
      const qBesideX = defaults.ox + PLOT_W + 52;
      const qBesideY = 630;
      const qCp1X = qHomeX - 16;
      const qCp1Y = 632;
      const qCp2X = defaults.ox + PLOT_W + 198;
      const qCp2Y = 628;
      const quotTrail = svgEl(
        'path',
        {
          d:
            'M ' +
            qHomeX.toFixed(1) +
            ' ' +
            qHomeY.toFixed(1) +
            ' C ' +
            qCp1X.toFixed(1) +
            ' ' +
            qCp1Y.toFixed(1) +
            ', ' +
            qCp2X.toFixed(1) +
            ' ' +
            qCp2Y.toFixed(1) +
            ', ' +
            qBesideX.toFixed(1) +
            ' ' +
            qBesideY.toFixed(1),
          fill: 'none',
          stroke: 'var(--sk-accent)',
          'stroke-width': 2.6,
          'stroke-dasharray': '7 7',
          'stroke-linecap': 'round',
          opacity: 0,
        },
        animLayer
      );

      // Traveling pills (created once, moved via transform).
      function makePill(text, width, height, fontSize, strokeColor, textColor, rx) {
        const g = svgEl('g', { transform: 'translate(0 0)', opacity: 0 }, animLayer);
        svgEl(
          'rect',
          {
            x: (-width * 0.5).toFixed(1),
            y: (-height * 0.5).toFixed(1),
            width: width.toFixed(1),
            height: height.toFixed(1),
            rx,
            fill: 'var(--sk-card)',
            stroke: strokeColor,
            'stroke-width': 3.2,
          },
          g
        );
        const t = svgEl(
          'text',
          {
            x: 0,
            y: (fontSize * 0.35).toFixed(1),
            'text-anchor': 'middle',
            'font-family': 'inherit',
            'font-size': fontSize,
            'font-weight': 650,
            fill: textColor,
          },
          g
        );
        setText(t, text);
        return g;
      }

      const travelNum = makePill(peakStr, 114, 52, 44, 'var(--sk-accent)', 'var(--sk-accent)', 9);
      const travelDen = makePill(rmsStr, 114, 52, 44, 'var(--sk-blue-line)', 'var(--sk-navy)', 9);
      const travelQuot = makePill(crestStr, 92, 46, 40, 'var(--sk-accent)', 'var(--sk-navy)', 8);

      return {
        key,
        ox: defaults.ox,
        data,
        stats,
        peakStr,
        rmsStr,
        crestStr,
        peakBarX,
        peakBarW,
        peakBarCenterX,
        peakBarRect,
        peakBarRib: peakBarLines.length > 0 ? peakBarLines[0] : null,
        peakBarGlint: peakBarLines.length > 1 ? peakBarLines[1] : null,
        blockX,
        blockW,
        blockCenterX,
        blockRight,
        rmsY,
        peakY: Y_ZERO - stats.peak * Y_SCALE,
        negPeakY: Y_ZERO + stats.peak * Y_SCALE,
        rollerL,
        rollerR,
        rollerLCx,
        rollerLCy,
        rollerRCx,
        rollerRCy,
        rmsGuide,
        peakGuide,
        negPeakGuide,
        block1,
        b1OuterRect,
        block2,
        block2Used,
        block2Unused,
        block2Cutline,
        b2ExtrudeTarget,
        b2OuterRect,
        origB2Clip,
        numEl,
        denEl,
        fracBar,
        eqEl,
        resEl,
        cancelUnits,
        cancelLines,
        numX,
        numY,
        denX,
        denY,
        fracBarX1,
        fracBarX2,
        fracBarY,
        fracCenterX,
        resX,
        resY,
        slots,
        passTrail,
        passLine,
        windowHighlight,
        excessBand,
        rmsDatumTick,
        riserLine,
        riserDot,
        quotTrail,
        qHomeX,
        qHomeY,
        qBesideX,
        qBesideY,
        qCp1X,
        qCp1Y,
        qCp2X,
        qCp2Y,
        travelNum,
        travelDen,
        travelQuot,
      };
    }

    const sideA = setupSide('a', Signals.A, statsA, {
      ox: 342,
      peakBarX: 678,
      peakBarW: 60,
      blockX: 754,
      blockW: 72,
      rollerLCx: 374,
      rollerRCx: 610,
      fracCenterX: 951,
      fracBarX1: 891,
      fracBarX2: 1011,
      resX: 916,
    });

    const sideB = setupSide('b', Signals.B, statsB, {
      ox: 1104,
      peakBarX: 1440,
      peakBarW: 60,
      blockX: 1516,
      blockW: 72,
      rollerLCx: 1136,
      rollerRCx: 1372,
      fracCenterX: 1713,
      fracBarX1: 1653,
      fracBarX2: 1773,
      resX: 1678,
    });

    this._state = {
      hasSignals: true,
      svg,
      animLayer,
      createdDefs,
      shaftRotor,
      driveBeltDash,
      sides: [sideA, sideB],
      maxOverallPeak,
      Y_ZERO,
      Y_SCALE,
      STEP_X,
      X_PAD,
      PLOT_W,
      NUM_SLOTS,
      BEAT_DUR,
      START_BEAT,
      CYCLE_DUR,
      ROLLER_R,
      currentStep: 1,
      setAttr,
      setText,
    };

    // Draw initial frame immediately so data appear right when the slide opens.
    this.draw(api, 0, 0);
  },

  step(n, api) {
    if (!this._state || !this._state.hasSignals) return;
    const clamped = Math.max(1, Math.min(3, n | 0));
    this._state.currentStep = clamped;
  },

  draw(api, t, dt) {
    const st = this._state;
    if (!st || !st.hasSignals) return;

    const {
      Y_ZERO,
      Y_SCALE,
      STEP_X,
      X_PAD,
      PLOT_W,
      NUM_SLOTS,
      BEAT_DUR,
      START_BEAT,
      CYCLE_DUR,
      ROLLER_R,
      setAttr,
      setText,
      currentStep,
      maxOverallPeak,
    } = st;

    const time = Number.isFinite(t) ? Math.max(0, t) : 0;
    const started = api && Number.isFinite(api.stepStarted) ? api.stepStarted : 0;
    const localT = Math.max(0, time - started);
    const cyc = Math.floor(localT / CYCLE_DUR);
    const c = localT - cyc * CYCLE_DUR;

    function clamp01(x) {
      return x <= 0 ? 0 : x >= 1 ? 1 : x;
    }
    function lerp(a, b, p) {
      return a + (b - a) * p;
    }
    function smooth(a, b, x) {
      const p = clamp01((x - a) / (b - a));
      return p * p * (3 - 2 * p);
    }
    function easeInOutCubic(p) {
      return p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) * 0.5;
    }
    function mod(n, m) {
      return ((n % m) + m) % m;
    }
    function quadBezier(x0, y0, cx, cy, x1, y1, u) {
      const mu = 1 - u;
      return {
        x: mu * mu * x0 + 2 * mu * u * cx + u * u * x1,
        y: mu * mu * y0 + 2 * mu * u * cy + u * u * y1,
      };
    }
    function cubicBezier(x0, y0, c1x, c1y, c2x, c2y, x1, y1, u) {
      const mu = 1 - u;
      const mu2 = mu * mu;
      const u2 = u * u;
      return {
        x: mu2 * mu * x0 + 3 * mu2 * u * c1x + 3 * mu * u2 * c2x + u2 * u * x1,
        y: mu2 * mu * y0 + 3 * mu2 * u * c1y + 3 * mu * u2 * c2y + u2 * u * y1,
      };
    }

    // Continuous monotonic beat clock with subtle Geneva detent on each notch.
    const rawBeat = START_BEAT + time / BEAT_DUR;
    const k = Math.floor(rawBeat);
    const f = rawBeat - k;
    const easedFrac = f - 0.12 * Math.sin(2 * Math.PI * f);
    const eb = k + easedFrac;

    // 1. Continuous rotary drive shaft (1 full clockwise turn = 8 beats), belt, and rollers.
    const shaftDeg = (eb % 8) * 45;
    setAttr(st.shaftRotor, 'transform', 'rotate(' + shaftDeg.toFixed(2) + ' 156 476)');
    if (st.driveBeltDash) {
      setAttr(st.driveBeltDash, 'stroke-dashoffset', ((eb * STEP_X) % 18).toFixed(2));
    }
    const rollerDeg = -((eb * (STEP_X / ROLLER_R) * (180 / Math.PI)) % 360);

    // Common step timing scalars.
    let cancelAmt = 0;
    let slashP1 = 0;
    let slashP2 = 0;
    let slashOpacity = 0;

    if (currentStep === 2) {
      cancelAmt = cyc === 0 ? smooth(0.0, 0.85, c) : 1;
      slashP1 = cyc === 0 ? smooth(0.75, 1.25, c) : smooth(0.35, 0.85, c);
      slashP2 = cyc === 0 ? smooth(1.05, 1.55, c) : smooth(0.65, 1.15, c);
      slashOpacity = cyc === 0 ? smooth(0.70, 0.82, c) : 0.3 + 0.7 * smooth(0.3, 0.55, c);
    } else if (currentStep === 3) {
      cancelAmt = 1;
      slashP1 = 1;
      slashP2 = 1;
      slashOpacity = 0.85;
    }

    // Step 3 synchronized m/s2 probe rises identically for A and B so both cross RMS = 2.00 together.
    let probeVal = maxOverallPeak;
    let rmsMatchPulse = 0;
    let s3Active = 0;
    if (currentStep === 3) {
      rmsMatchPulse = smooth(0.0, 0.35, c) * (1 - smooth(0.95, 1.35, c));
      const riseUp = easeInOutCubic(smooth(1.0, 3.2, c));
      const retDown = easeInOutCubic(smooth(7.4, 8.5, c));
      const rise = riseUp * (1 - retDown);
      probeVal = maxOverallPeak * rise;
      s3Active = riseUp * (1 - smooth(7.9, 8.6, c));
    }

    for (let s = 0; s < st.sides.length; s++) {
      const side = st.sides[s];
      const arr = side.data;
      const len = side.stats.len;
      const fullPeak = side.stats.peak;
      const rms = side.stats.rms;

      // Feed rollers rotate counter-clockwise to pull the paper strip leftward.
      setAttr(
        side.rollerL,
        'transform',
        'rotate(' + rollerDeg.toFixed(1) + ' ' + side.rollerLCx + ' ' + side.rollerLCy + ')'
      );
      setAttr(
        side.rollerR,
        'transform',
        'rotate(' + rollerDeg.toFixed(1) + ' ' + side.rollerRCx + ' ' + side.rollerRCy + ')'
      );

      // Running peak during initial opening fill so Peak bars grow from actual recorded samples.
      let peakPrev = 0;
      let peakCurr = 0;
      if (k >= 7) {
        peakPrev = fullPeak;
        peakCurr = fullPeak;
      } else {
        for (let i = 0; i <= k; i++) {
          const vAbs = Math.abs(arr[mod(i, len)]);
          if (i < k && vAbs > peakPrev) peakPrev = vAbs;
          if (vAbs > peakCurr) peakCurr = vAbs;
        }
        if (k === 0) peakPrev = peakCurr;
      }
      const barVal =
        currentStep === 1 && cyc === 0 && k < 7 ? lerp(peakPrev, peakCurr, easedFrac) : fullPeak;

      // Stem accent logic (orange reserved for the current visual focus).
      let accentStems = false;
      if (currentStep === 1) {
        accentStems = cyc === 0 ? c >= 2.8 : c >= 1.2 && c <= 6.8;
      } else if (currentStep === 3) {
        accentStems = side.key === 'b' && probeVal >= fullPeak - 0.01;
      }

      // Update the 9 seamless strip-chart stems.
      for (let j = 0; j < NUM_SLOTS; j++) {
        const slot = side.slots[j];
        const seq = k - 7 + j;
        const vis = seq >= 0 ? 1 : 0;
        const x = side.ox + X_PAD + j * STEP_X - easedFrac * STEP_X;
        setAttr(slot.g, 'transform', 'translate(' + x.toFixed(1) + ' 0)');

        if (slot.prevVis !== vis) {
          slot.prevVis = vis;
          setAttr(slot.g, 'opacity', vis);
        }

        if (vis) {
          const idx = mod(seq, len);
          const accentKey = accentStems ? 1 : 0;
          if (slot.prevIdx !== idx || slot.prevAccent !== accentKey) {
            slot.prevIdx = idx;
            slot.prevAccent = accentKey;
            const v = arr[idx];
            const yVal = Y_ZERO - v * Y_SCALE;
            const isZero = Math.abs(v) < 0.01;
            const isPeak = Math.abs(v) >= fullPeak - 0.01;

            setAttr(slot.line, 'y2', yVal.toFixed(1));
            setAttr(slot.line, 'stroke-width', isZero ? 0 : isPeak ? 8 : 6);
            setAttr(
              slot.line,
              'stroke',
              isPeak
                ? accentStems
                  ? 'var(--sk-accent)'
                  : 'var(--sk-blue-band)'
                : 'var(--sk-blue-mid)'
            );

            setAttr(slot.dot, 'cy', yVal.toFixed(1));
            setAttr(slot.dot, 'r', isZero ? 7.5 : isPeak ? 10.5 : 8);
            setAttr(
              slot.dot,
              'fill',
              isZero
                ? 'var(--sk-card)'
                : isPeak
                  ? accentStems
                    ? 'var(--sk-accent)'
                    : 'var(--sk-blue-band)'
                  : 'var(--sk-blue-mid)'
            );
          }
        }
      }

      // Peak bar geometry (uniform crisp 4 px outlines).
      const barH = Math.max(0, barVal * Y_SCALE);
      const barTop = Y_ZERO - barH;
      if (side.peakBarRect) {
        setAttr(side.peakBarRect, 'y', barTop.toFixed(1));
        setAttr(side.peakBarRect, 'height', barH.toFixed(1));
        setAttr(side.peakBarRect, 'opacity', barH < 1 ? 0 : 1);
        const barColor =
          currentStep === 1 && (cyc > 0 || c >= 3.2) && c <= 8.4
            ? 'var(--sk-accent)'
            : 'var(--sk-blue-mid)';
        setAttr(side.peakBarRect, 'fill', barColor);
      }
      if (side.peakBarRib) {
        setAttr(side.peakBarRib, 'y1', Math.min(Y_ZERO - 6, barTop + 12).toFixed(1));
        setAttr(side.peakBarRib, 'y2', (Y_ZERO - 12).toFixed(1));
        setAttr(
          side.peakBarRib,
          'stroke',
          currentStep === 1 && (cyc > 0 || c >= 3.2) && c <= 8.4
            ? 'var(--sk-accent)'
            : 'var(--sk-blue-band)'
        );
        setAttr(side.peakBarRib, 'opacity', barH < 28 ? 0 : currentStep === 1 && (cyc > 0 || c >= 3.2) && c <= 8.4 ? 0.25 : 1);
      }
      if (side.peakBarGlint) {
        setAttr(side.peakBarGlint, 'y1', (barTop + 8).toFixed(1));
        setAttr(side.peakBarGlint, 'y2', (barTop + 8).toFixed(1));
        setAttr(side.peakBarGlint, 'opacity', barH < 18 ? 0 : 0.65);
      }

      // RMS calibration block stack reveal (strictly 1 RMS = 72 px high, extruded cleanly).
      let b1p = 1;
      let b2p = 1;
      let unusedP = 1;
      let cutlineP = 1;
      if (currentStep === 1 && cyc === 0 && rawBeat < 8.0) {
        b1p = smooth(3.0, 5.0, rawBeat);
        b2p = smooth(5.2, 6.9, rawBeat);
        unusedP = smooth(6.5, 7.4, rawBeat);
        cutlineP = smooth(6.7, 7.5, rawBeat);
      }
      if (side.block1) {
        setAttr(side.block1, 'transform', 'translate(0 ' + ((1 - b1p) * 18).toFixed(1) + ')');
        setAttr(side.block1, 'opacity', b1p.toFixed(2));
      }
      if (side.b1OuterRect) {
        const matchHighlight = currentStep === 3 && rmsMatchPulse > 0.2;
        setAttr(
          side.b1OuterRect,
          'stroke',
          matchHighlight ? 'var(--sk-blue-band)' : 'var(--sk-navy)'
        );
        setAttr(side.b1OuterRect, 'stroke-width', matchHighlight ? 5 : 4);
      }
      if (side.b2ExtrudeTarget) {
        const b2Travel = side.key === 'a' ? (side.rmsY - side.peakY) : rms * Y_SCALE;
        setAttr(
          side.b2ExtrudeTarget,
          'transform',
          'translate(0 ' + ((1 - b2p) * b2Travel).toFixed(1) + ')'
        );
        setAttr(side.b2ExtrudeTarget, 'opacity', b2p > 0.02 ? 1 : 0);
      }
      if (side.b2OuterRect) {
        const b2Accent = currentStep === 3 && side.key === 'b' && probeVal > rms + 0.05;
        setAttr(
          side.b2OuterRect,
          'stroke',
          b2Accent ? 'var(--sk-accent)' : 'var(--sk-navy)'
        );
      }
      if (side.block2Unused) {
        setAttr(side.block2Unused, 'opacity', unusedP.toFixed(2));
      }
      if (side.block2Cutline) {
        setAttr(side.block2Cutline, 'opacity', cutlineP.toFixed(2));
      }

      // Guide lines: always span x1 = ox cleanly so scrolling never snaps horizontally.
      let peakGuideY = side.peakY;
      let negPeakGuideY = side.negPeakY;
      let peakGuideOp = 0.88;
      let negGuideOp = 0.85;
      let peakGuideStroke = 'var(--sk-blue-mid)';
      let peakGuideW = 2.6;
      let rmsGuideOp = 0.72;
      let rmsGuideW = 2.6;
      let rmsGuideStroke = 'var(--sk-blue-line)';

      if (currentStep === 1) {
        peakGuideY = barTop;
        negPeakGuideY = Y_ZERO + barH;
        const gIn = cyc === 0 ? smooth(1.8, 2.6, rawBeat) : 1;
        peakGuideOp = 0.88 * gIn;
        negGuideOp = 0.82 * gIn;
        rmsGuideOp = 0.75 * b1p;
        if (cyc > 0 || c >= 3.2) {
          peakGuideStroke = 'var(--sk-accent)';
          peakGuideW = 3.2;
        }
      } else if (currentStep === 3) {
        const sideVal = Math.min(fullPeak, probeVal);
        peakGuideY = Y_ZERO - sideVal * Y_SCALE;
        negPeakGuideY = Y_ZERO + sideVal * Y_SCALE;
        peakGuideOp = sideVal < 0.05 ? 0.25 : 0.96;
        negGuideOp = sideVal < 0.05 ? 0.20 : 0.85;
        if (sideVal > rms + 0.02 && side.key === 'b') {
          peakGuideStroke = 'var(--sk-accent)';
          peakGuideW = 3.8;
        } else if (sideVal > rms + 0.02) {
          peakGuideStroke = 'var(--sk-blue-band)';
          peakGuideW = 3.2;
        }
        rmsGuideW = 2.6 + 1.8 * rmsMatchPulse;
        rmsGuideOp = 0.72 + 0.28 * rmsMatchPulse;
        if (rmsMatchPulse > 0.15) rmsGuideStroke = 'var(--sk-blue-band)';
      }

      if (side.peakGuide) {
        setAttr(side.peakGuide, 'x1', side.ox);
        setAttr(side.peakGuide, 'x2', side.peakBarX.toFixed(1));
        setAttr(side.peakGuide, 'y1', peakGuideY.toFixed(1));
        setAttr(side.peakGuide, 'y2', peakGuideY.toFixed(1));
        setAttr(side.peakGuide, 'stroke', peakGuideStroke);
        setAttr(side.peakGuide, 'stroke-width', peakGuideW.toFixed(1));
        setAttr(side.peakGuide, 'opacity', peakGuideOp.toFixed(2));
      }
      if (side.negPeakGuide) {
        setAttr(side.negPeakGuide, 'x1', side.ox);
        setAttr(side.negPeakGuide, 'x2', side.ox + PLOT_W);
        setAttr(side.negPeakGuide, 'y1', negPeakGuideY.toFixed(1));
        setAttr(side.negPeakGuide, 'y2', negPeakGuideY.toFixed(1));
        setAttr(side.negPeakGuide, 'opacity', negGuideOp.toFixed(2));
      }
      if (side.rmsGuide) {
        setAttr(side.rmsGuide, 'x1', side.ox);
        setAttr(side.rmsGuide, 'x2', side.blockRight.toFixed(1));
        setAttr(side.rmsGuide, 'y1', side.rmsY.toFixed(1));
        setAttr(side.rmsGuide, 'y2', side.rmsY.toFixed(1));
        setAttr(side.rmsGuide, 'stroke', rmsGuideStroke);
        setAttr(side.rmsGuide, 'stroke-width', rmsGuideW.toFixed(1));
        setAttr(side.rmsGuide, 'opacity', rmsGuideOp.toFixed(2));
      }

      // Step 3 excess-above-RMS fill & vertical caliper riser beside Peak bar.
      if (currentStep === 3) {
        const sideVal = Math.min(fullPeak, probeVal);
        const guideY = Y_ZERO - sideVal * Y_SCALE;
        const exH = Math.max(0, side.rmsY - guideY);
        setAttr(side.excessBand, 'y', guideY.toFixed(1));
        setAttr(side.excessBand, 'height', exH.toFixed(1));
        setAttr(side.excessBand, 'opacity', exH > 0.5 ? (0.94 * s3Active).toFixed(2) : 0);

        setAttr(side.rmsDatumTick, 'opacity', (smooth(0.15, 0.55, s3Active) * 0.9).toFixed(2));
        setAttr(side.riserLine, 'y2', guideY.toFixed(1));
        setAttr(side.riserLine, 'opacity', (sideVal > 0.08 ? s3Active : 0).toFixed(2));
        setAttr(side.riserDot, 'cy', guideY.toFixed(1));
        setAttr(side.riserDot, 'opacity', (sideVal > 0.08 ? s3Active : 0).toFixed(2));
      } else {
        setAttr(side.excessBand, 'opacity', 0);
        setAttr(side.rmsDatumTick, 'opacity', 0);
        setAttr(side.riserLine, 'opacity', 0);
        setAttr(side.riserDot, 'opacity', 0);
      }

      // Fraction layout, horizontal shift for m/s2 units, and travel animations.
      let numOp = 1;
      let denOp = 1;
      let barReveal = 1;
      let showResult = true;
      let resOp = 1;
      let eqOp = 1;

      // Reset traveling pills cleanly before assigning active step state.
      let tNumOp = 0;
      let tDenOp = 0;
      let tQuotOp = 0;
      let tTrailOp = 0;
      let passOp = 0;
      let passX = side.ox;
      let winHlOp = 0;

      if (currentStep === 1) {
        if (cyc === 0) {
          const travelU = easeInOutCubic(smooth(4.0, 5.2, c));
          tNumOp = smooth(3.85, 4.05, c) * (1 - smooth(5.05, 5.28, c));
          tDenOp = smooth(3.85, 4.05, c) * (1 - smooth(5.05, 5.28, c));

          const numSrcY = Math.max(358, side.peakY + 26);
          const numDstY = side.numY - 15;
          const numCpY = Math.max(344, Math.min(numSrcY, numDstY) - 18);
          const nPos = quadBezier(
            side.peakBarCenterX,
            numSrcY,
            (side.peakBarCenterX + side.numX) * 0.5,
            numCpY,
            side.numX,
            numDstY,
            travelU
          );
          setAttr(side.travelNum, 'transform', 'translate(' + nPos.x.toFixed(1) + ' ' + nPos.y.toFixed(1) + ')');

          const denSrcY = Y_ZERO - rms * Y_SCALE * 0.5;
          const denDstY = side.denY - 15;
          const dPos = quadBezier(
            side.blockCenterX,
            denSrcY,
            (side.blockCenterX + side.denX) * 0.5,
            Math.max(denSrcY, denDstY) + 12,
            side.denX,
            denDstY,
            travelU
          );
          setAttr(side.travelDen, 'transform', 'translate(' + dPos.x.toFixed(1) + ' ' + dPos.y.toFixed(1) + ')');

          numOp = smooth(5.0, 5.3, c);
          denOp = smooth(5.0, 5.3, c);
          barReveal = smooth(5.1, 5.45, c);
          showResult = c >= 5.45;
          eqOp = showResult ? smooth(5.45, 5.75, c) : 0.45;
          resOp = showResult ? smooth(5.45, 5.8, c) : 0.55;
        } else {
          // Subtle replay reinforcement of peak numerator & RMS denominator journey (results stay visible).
          const travelU = easeInOutCubic(smooth(1.8, 3.0, c));
          tNumOp = smooth(1.65, 1.85, c) * (1 - smooth(2.85, 3.1, c));
          tDenOp = smooth(1.65, 1.85, c) * (1 - smooth(2.85, 3.1, c));

          const numSrcY = Math.max(358, side.peakY + 26);
          const numDstY = side.numY - 15;
          const numCpY = Math.max(344, Math.min(numSrcY, numDstY) - 18);
          const nPos = quadBezier(
            side.peakBarCenterX,
            numSrcY,
            (side.peakBarCenterX + side.numX) * 0.5,
            numCpY,
            side.numX,
            numDstY,
            travelU
          );
          setAttr(side.travelNum, 'transform', 'translate(' + nPos.x.toFixed(1) + ' ' + nPos.y.toFixed(1) + ')');

          const denSrcY = Y_ZERO - rms * Y_SCALE * 0.5;
          const denDstY = side.denY - 15;
          const dPos = quadBezier(
            side.blockCenterX,
            denSrcY,
            (side.blockCenterX + side.denX) * 0.5,
            Math.max(denSrcY, denDstY) + 12,
            side.denX,
            denDstY,
            travelU
          );
          setAttr(side.travelDen, 'transform', 'translate(' + dPos.x.toFixed(1) + ' ' + dPos.y.toFixed(1) + ')');

          numOp = 1;
          denOp = 1;
          barReveal = 1;
          showResult = true;
          eqOp = 1;
          resOp = 1;
        }
      } else if (currentStep === 2) {
        // Quotient travels beside the full window while recorder sweeps a new pass.
        const go = easeInOutCubic(smooth(1.6, 2.9, c));
        const back = easeInOutCubic(smooth(4.1, 5.2, c));
        const u = go * (1 - back);
        const qPos = cubicBezier(
          side.qHomeX,
          side.qHomeY,
          side.qCp1X,
          side.qCp1Y,
          side.qCp2X,
          side.qCp2Y,
          side.qBesideX,
          side.qBesideY,
          u
        );
        setAttr(side.travelQuot, 'transform', 'translate(' + qPos.x.toFixed(1) + ' ' + qPos.y.toFixed(1) + ')');
        tQuotOp = smooth(1.52, 1.72, c) * (1 - smooth(5.05, 5.28, c));
        tTrailOp = 0.65 * smooth(1.6, 2.1, c) * (1 - smooth(4.9, 5.4, c));

        const passP = easeInOutCubic(smooth(1.6, 3.6, c));
        passX = side.ox + passP * PLOT_W;
        passOp = smooth(1.55, 1.8, c) * (1 - smooth(3.45, 3.8, c));
        winHlOp = 0.85 * smooth(2.65, 3.05, c) * (1 - smooth(3.9, 4.4, c));
      }

      // Apply traveling pills, trail, pass sweep, and window highlight.
      setAttr(side.travelNum, 'opacity', tNumOp.toFixed(2));
      setAttr(side.travelDen, 'opacity', tDenOp.toFixed(2));
      setAttr(side.travelQuot, 'opacity', tQuotOp.toFixed(2));
      setAttr(side.quotTrail, 'opacity', tTrailOp.toFixed(2));

      setAttr(side.passLine, 'x', (passX - 2).toFixed(1));
      setAttr(side.passLine, 'opacity', passOp.toFixed(2));
      setAttr(side.passTrail, 'x', (passX - 24).toFixed(1));
      setAttr(side.passTrail, 'opacity', (passOp * 0.72).toFixed(2));
      setAttr(side.windowHighlight, 'opacity', winHlOp.toFixed(2));

      // Apply fraction positions, unit cancellation, and calculated result text.
      const shiftX = -62 * cancelAmt;
      const numFill =
        currentStep === 1 && (cyc > 0 || c >= 5.0)
          ? 'var(--sk-accent)'
          : 'var(--sk-navy)';
      setAttr(side.numEl, 'transform', 'translate(' + shiftX.toFixed(1) + ' 0)');
      setAttr(side.numEl, 'fill', numFill);
      setAttr(side.numEl, 'opacity', numOp.toFixed(2));

      setAttr(side.denEl, 'transform', 'translate(' + shiftX.toFixed(1) + ' 0)');
      setAttr(side.denEl, 'opacity', denOp.toFixed(2));

      if (side.fracBar) {
        const expX1 = side.fracBarX1 - 37 * cancelAmt;
        const expX2 = side.fracBarX2 + 37 * cancelAmt;
        const halfW = (expX2 - expX1) * 0.5 * barReveal;
        const midX = (expX1 + expX2) * 0.5;
        setAttr(side.fracBar, 'x1', (midX - halfW).toFixed(1));
        setAttr(side.fracBar, 'x2', (midX + halfW).toFixed(1));
        setAttr(side.fracBar, 'opacity', barReveal > 0.01 ? 1 : 0);
      }

      setAttr(side.eqEl, 'opacity', eqOp.toFixed(2));
      setText(side.resEl, showResult ? side.crestStr : '–');
      setAttr(side.resEl, 'opacity', resOp.toFixed(2));
      setAttr(
        side.resEl,
        'fill',
        currentStep === 3 && side.key === 'b' && probeVal > rms + 0.02
          ? 'var(--sk-accent)'
          : 'var(--sk-navy)'
      );

      if (side.cancelUnits) {
        const unitShift = 7 * cancelAmt;
        setAttr(side.cancelUnits, 'transform', 'translate(' + unitShift.toFixed(1) + ' 0)');
        setAttr(side.cancelUnits, 'opacity', cancelAmt.toFixed(2));
        for (let i = 0; i < side.cancelLines.length; i++) {
          const cl = side.cancelLines[i];
          const p = i === 0 ? slashP1 : slashP2;
          setAttr(cl.el, 'stroke-dashoffset', ((1 - p) * cl.len).toFixed(1));
          setAttr(cl.el, 'opacity', slashOpacity.toFixed(2));
        }
      }
    }
  },

  dispose() {
    const st = this._state;
    if (!st) return;
    if (st.hasSignals) {
      if (st.animLayer && st.animLayer.parentNode) {
        st.animLayer.parentNode.removeChild(st.animLayer);
      }
      if (st.createdDefs) {
        for (let i = 0; i < st.createdDefs.length; i++) {
          const d = st.createdDefs[i];
          if (d && d.parentNode) d.parentNode.removeChild(d);
        }
      }
      for (let s = 0; s < st.sides.length; s++) {
        const side = st.sides[s];
        if (side.b2ExtrudeTarget) {
          if (side.origB2Clip) {
            side.b2ExtrudeTarget.setAttribute('clip-path', side.origB2Clip);
          } else {
            side.b2ExtrudeTarget.removeAttribute('clip-path');
          }
          side.b2ExtrudeTarget.removeAttribute('transform');
        }
        if (side.numEl) side.numEl.removeAttribute('transform');
        if (side.denEl) side.denEl.removeAttribute('transform');
        if (side.cancelUnits) {
          side.cancelUnits.removeAttribute('transform');
          side.cancelUnits.setAttribute('opacity', '0');
        }
        if (side.rollerL) side.rollerL.removeAttribute('transform');
        if (side.rollerR) side.rollerR.removeAttribute('transform');
        if (side.slots) {
          for (let j = 0; j < side.slots.length; j++) {
            const g = side.slots[j].g;
            if (g && g.parentNode) g.parentNode.removeChild(g);
          }
        }
      }
      if (st.shaftRotor) st.shaftRotor.removeAttribute('transform');
    }
    this._state = null;
  },
});

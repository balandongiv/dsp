Scene.register('waveform-length-definition', {
  _state: { ready: false },

  setup(api) {
    const root = api && api.slide ? api.slide : document;
    const q = (id) => root.querySelector('#waveform-length-definition-' + id);

    const NS = 'http://www.w3.org/2000/svg';
    const el = (tag, attrs) => {
      const node = document.createElementNS(NS, tag);
      if (attrs) {
        for (const k in attrs) node.setAttribute(k, String(attrs[k]));
      }
      return node;
    };

    const gridLayer = q('grid-layer');
    const axisTicksLayer = q('axis-ticks-layer');
    const tapeDividers = q('tape-dividers');
    const tapeTicksLayer = q('tape-ticks-layer');
    const stemsLayer = q('stems-layer');
    const tracesLayer = q('traces-layer');
    const dotsLayer = q('dots-layer');
    const piecesLayer = q('pieces-layer');
    const labelsLayer = q('labels-layer');
    const staircase = q('staircase');

    [
      gridLayer, axisTicksLayer, tapeDividers, tapeTicksLayer,
      stemsLayer, tracesLayer, dotsLayer, piecesLayer, labelsLayer,
    ].forEach((g) => {
      if (g) g.replaceChildren();
    });

    if (typeof Signals === 'undefined' || !Signals || !Array.isArray(Signals.S) || Signals.S.length < 2) {
      this._state = { ready: false };
      return;
    }

    const S = Signals.S.slice();
    const n = S.length;
    const maxVal = Math.max(1, ...S);
    const diffs = [];
    const absDiffs = [];
    let totalWL = 0;
    for (let i = 0; i < n - 1; i++) {
      const d = S[i + 1] - S[i];
      diffs.push(d);
      const a = Math.abs(d);
      absDiffs.push(a);
      totalWL += a;
    }

    // Shared exact scale: same px per m/s² on plot and horizontal tape
    const PLOT_X0 = 246;
    const PLOT_X_GRID_END = 1044;
    const PLOT_Y_TOP = 410;
    const PLOT_Y_ZERO = 740;
    const PLOT_H = PLOT_Y_ZERO - PLOT_Y_TOP; // 330 px
    const PX_PER_UNIT = PLOT_H / maxVal;     // 66 px per m/s² for maxVal=5

    const SAMPLE_X0 = 340;
    const SAMPLE_DX = n > 2 ? 656 / (n - 1) : 164; // 164 px for 5 samples
    const sampleX = (i) => SAMPLE_X0 + i * SAMPLE_DX;
    const valueY = (v) => PLOT_Y_ZERO - v * PX_PER_UNIT;

    const TAPE_X0 = 1185;
    const TAPE_Y = 515;
    const BAR_THICK = 40;
    const LABEL_TAPE_Y = 442;

    // 1. Build plot gridlines and y-axis ticks (0..maxVal)
    for (let v = 0; v <= maxVal; v++) {
      const y = valueY(v);
      if (v > 0) {
        gridLayer.appendChild(el('line', {
          x1: PLOT_X0,
          y1: y,
          x2: PLOT_X_GRID_END,
          y2: y,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 2,
          'stroke-dasharray': '6 6',
        }));
      }
      axisTicksLayer.appendChild(el('line', {
        x1: PLOT_X0 - 10,
        y1: y,
        x2: PLOT_X0,
        y2: y,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }));
      const txt = el('text', {
        x: PLOT_X0 - 28,
        y: y + 13,
        'text-anchor': 'end',
        'font-family': 'inherit',
        'font-weight': '650',
        'font-size': 40,
        fill: 'var(--sk-navy)',
      });
      txt.textContent = String(v);
      axisTicksLayer.appendChild(txt);
    }

    // 2. Build x-axis ticks and labels (1..n)
    for (let i = 0; i < n; i++) {
      const x = sampleX(i);
      axisTicksLayer.appendChild(el('line', {
        x1: x,
        y1: PLOT_Y_ZERO,
        x2: x,
        y2: PLOT_Y_ZERO + 12,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      }));
      const txt = el('text', {
        x,
        y: 791,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-weight': '650',
        'font-size': 40,
        fill: 'var(--sk-navy)',
      });
      txt.textContent = String(i + 1);
      axisTicksLayer.appendChild(txt);
    }

    // 3. Build horizontal tape unit dividers & ruler ticks (0..totalWL)
    for (let u = 0; u <= totalWL; u++) {
      const x = TAPE_X0 + u * PX_PER_UNIT;
      if (u > 0 && u < totalWL) {
        tapeDividers.appendChild(el('line', {
          x1: x,
          y1: TAPE_Y - BAR_THICK / 2,
          x2: x,
          y2: TAPE_Y + BAR_THICK / 2,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 2,
          'stroke-dasharray': '4 4',
        }));
      }
      const isMajor = (u % 2 === 0 && u < totalWL);
      tapeTicksLayer.appendChild(el('line', {
        x1: x,
        y1: 543,
        x2: x,
        y2: isMajor ? 559 : 553,
        stroke: isMajor ? 'var(--sk-navy)' : 'var(--sk-blue-line)',
        'stroke-width': isMajor ? 3.5 : 2.5,
        'stroke-linecap': 'round',
      }));
      if (isMajor) {
        const lbl = el('text', {
          x,
          y: 609,
          'text-anchor': 'middle',
          'font-family': 'inherit',
          'font-weight': '650',
          'font-size': 40,
          fill: 'var(--sk-navy)',
        });
        lbl.textContent = String(u);
        tapeTicksLayer.appendChild(lbl);
      }
    }

    // 4. Build staircase path & walking polyline nodes
    const walkNodes = [];
    let stairD = '';
    for (let i = 0; i < n; i++) {
      const x = sampleX(i);
      const y = valueY(S[i]);
      if (i === 0) {
        stairD += 'M ' + x + ' ' + y;
        walkNodes.push({ x, y, stepIdx: -1 });
      } else {
        const prevY = valueY(S[i - 1]);
        stairD += ' L ' + x + ' ' + prevY + ' L ' + x + ' ' + y;
        walkNodes.push({ x, y: prevY, stepIdx: i - 1, phase: 'horiz' });
        walkNodes.push({ x, y, stepIdx: i - 1, phase: 'vert' });
      }
    }
    staircase.setAttribute('d', stairD);

    // Compute cumulative segment distances for constant-speed walking dot
    const walkCum = [0];
    for (let i = 1; i < walkNodes.length; i++) {
      const dx = walkNodes[i].x - walkNodes[i - 1].x;
      const dy = walkNodes[i].y - walkNodes[i - 1].y;
      walkCum.push(walkCum[i - 1] + Math.hypot(dx, dy));
    }
    const walkTotalLen = walkCum[walkCum.length - 1];

    // 5. Build stems and sample dots
    const stems = [];
    const dots = [];
    for (let i = 0; i < n; i++) {
      const x = sampleX(i);
      const y = valueY(S[i]);
      const sg = el('g', {});
      const stem = el('line', {
        x1: x,
        y1: PLOT_Y_ZERO,
        x2: x,
        y2: y,
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
      });
      sg.appendChild(stem);
      stemsLayer.appendChild(sg);
      stems.push({ el: stem, x, y, baseY: PLOT_Y_ZERO });

      const dot = el('circle', {
        cx: x,
        cy: y,
        r: 10,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 4,
      });
      dotsLayer.appendChild(dot);
      dots.push(dot);
    }

    // 6. Build pale traces, movable vertical/horizontal pieces, and upright label badges
    const pieces = [];
    let cumUnits = 0;
    for (let k = 0; k < n - 1; k++) {
      const d = diffs[k];
      const absD = absDiffs[k];
      const isDown = d < 0;
      const L = absD * PX_PER_UNIT;
      const plotCx = sampleX(k + 1);
      const yA = valueY(S[k]);
      const yB = valueY(S[k + 1]);
      const plotCy = (yA + yB) / 2;
      const tapeCx = TAPE_X0 + (cumUnits + absD / 2) * PX_PER_UNIT;
      const startDeg = isDown ? 180 : 0;

      // Chevron pointing UP (-y) in piece local coordinates
      const stemHalf = Math.min(L * 0.30, 50);
      const wingW = 10;
      const wingH = 12;
      const chevD =
        'M 0 ' + stemHalf +
        ' L 0 ' + (-stemHalf) +
        ' M ' + (-wingW) + ' ' + (-stemHalf + wingH) +
        ' L 0 ' + (-stemHalf) +
        ' L ' + wingW + ' ' + (-stemHalf + wingH);

      // Static pale ghost trace left on staircase
      const tg = el('g', {
        transform: 'translate(' + plotCx + ' ' + plotCy + ') rotate(' + startDeg + ')',
        opacity: '0',
      });
      const tRect = el('rect', {
        x: -BAR_THICK / 2,
        y: -L / 2,
        width: BAR_THICK,
        height: L,
        rx: 5,
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2.5,
        'stroke-dasharray': '7 5',
      });
      const tChev = el('path', {
        d: chevD,
        fill: 'none',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 3.5,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
      });
      tg.appendChild(tRect);
      tg.appendChild(tChev);
      tracesLayer.appendChild(tg);

      // Solid moving piece
      const pg = el('g', {
        transform: 'translate(' + plotCx + ' ' + plotCy + ') rotate(' + startDeg + ')',
        opacity: '0',
      });
      const pHalo = el('rect', {
        x: -BAR_THICK / 2 - 4.5,
        y: -L / 2 - 4.5,
        width: BAR_THICK + 9,
        height: L + 9,
        rx: 8,
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': 5,
        opacity: '0',
      });
      const pRect = el('rect', {
        x: -BAR_THICK / 2,
        y: -L / 2,
        width: BAR_THICK,
        height: L,
        rx: 5,
        fill: isDown ? 'var(--sk-navy)' : 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
        'stroke-linejoin': 'round',
      });
      const pChev = el('path', {
        d: chevD,
        fill: 'none',
        stroke: 'var(--sk-card)',
        'stroke-width': 4.5,
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
      });
      pg.appendChild(pHalo);
      pg.appendChild(pRect);
      pg.appendChild(pChev);
      piecesLayer.appendChild(pg);

      // Upright white-plate number badge
      const lg = el('g', {
        transform: 'translate(' + (plotCx - 58) + ' ' + plotCy + ')',
        opacity: '0',
      });
      const lPlate = el('rect', {
        x: -22,
        y: -24,
        width: 44,
        height: 48,
        rx: 9,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': 2.5,
      });
      const lText = el('text', {
        x: 0,
        y: 14,
        'text-anchor': 'middle',
        'font-family': 'inherit',
        'font-weight': '650',
        'font-size': 40,
        fill: 'var(--sk-navy)',
      });
      lText.textContent = String(absD);
      lg.appendChild(lPlate);
      lg.appendChild(lText);
      labelsLayer.appendChild(lg);

      pieces.push({
        k, d, absD, isDown, L,
        plotCx, plotCy,
        plotLabelX: plotCx - 58,
        plotLabelY: plotCy,
        tapeCx, tapeCy: TAPE_Y,
        tapeLabelX: tapeCx,
        tapeLabelY: LABEL_TAPE_Y,
        cumBeforeUnits: cumUnits,
        cumAfterUnits: cumUnits + absD,
        startDeg,
        yMin: Math.min(yA, yB),
        yMax: Math.max(yA, yB),
        xLeft: sampleX(k),
        xRight: sampleX(k + 1),
        traceGroup: tg,
        traceRect: tRect,
        traceChev: tChev,
        pieceGroup: pg,
        pieceHalo: pHalo,
        pieceRect: pRect,
        labelGroup: lg,
        labelPlate: lPlate,
      });

      cumUnits += absD;
    }

    this._state = {
      ready: true,
      step: 1,
      S, n, diffs, absDiffs, totalWL,
      PX_PER_UNIT,
      TAPE_X0,
      TAPE_Y,
      TAPE_X_END: TAPE_X0 + totalWL * PX_PER_UNIT,
      sampleX, valueY,
      walkNodes, walkCum, walkTotalLen,
      stems, dots, staircase,
      pairFrame: q('pair-frame'),
      flipGuide: q('flip-guide'),
      flipArc: q('flip-arc'),
      flipHead: q('flip-head'),
      cursor: q('cursor'),
      totalText: q('total-text'),
      totalUnderline: q('total-underline'),
      walker: q('walker'),
      tapeWalker: q('tape-walker'),
      pieces,
      lastTotalStr: '–',
      lastFlipIdx: -1,
    };

    this.draw(api, 0, 0);
  },

  step(n, api) {
    if (!this._state || !this._state.ready) return;
    this._state.step = Math.max(1, Math.min(3, n || 1));
  },

  draw(api, t) {
    const st = this._state;
    if (!st || !st.ready) return;

    const step = st.step;
    const stepStart = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const u = Math.max(0, t - stepStart);

    const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
    const ease = (p) => (p < 0.5 ? 4 * p * p * p : 1 - Math.pow(-2 * p + 2, 3) / 2);
    const easeOut = (p) => 1 - Math.pow(1 - p, 3);
    const lerp = (a, b, p) => a + (b - a) * p;
    const seg = (val, a, b) => clamp((val - a) / (b - a), 0, 1);

    const fmt = (num) => num.toFixed(1);

    const setTotal = (str) => {
      if (st.lastTotalStr !== str) {
        st.totalText.textContent = str;
        st.lastTotalStr = str;
      }
    };

    const setFlipArc = (piece, opacity) => {
      if (!piece || opacity <= 0.01) {
        st.flipGuide.setAttribute('opacity', '0');
        return;
      }
      if (st.lastFlipIdx !== piece.k) {
        const r = piece.L / 2 + 11; // 44 px for |d|=1: stays cleanly below p2
        const cx = piece.plotCx;
        const cy = piece.plotCy;
        const yBot = cy + r;
        const yTop = cy - r;
        const dArc = 'M ' + fmt(cx) + ' ' + fmt(yBot) +
          ' A ' + fmt(r) + ' ' + fmt(r) + ' 0 0 0 ' + fmt(cx) + ' ' + fmt(yTop);
        st.flipArc.setAttribute('d', dArc);
        const dHead = 'M ' + fmt(cx + 12) + ' ' + fmt(yTop - 7) +
          ' L ' + fmt(cx - 2) + ' ' + fmt(yTop) +
          ' L ' + fmt(cx + 10) + ' ' + fmt(yTop + 8) + ' Z';
        st.flipHead.setAttribute('d', dHead);
        st.lastFlipIdx = piece.k;
      }
      st.flipGuide.setAttribute('opacity', fmt(opacity));
    };

    const setPairFrame = (piece, opacity) => {
      if (!piece || opacity <= 0.01) {
        st.pairFrame.setAttribute('opacity', '0');
        return;
      }
      const x = piece.xLeft - 22;
      const w = piece.xRight - piece.xLeft + 44;
      const top = Math.max(391, piece.yMin - 18);
      const bot = piece.yMax + 20;
      st.pairFrame.setAttribute('x', fmt(x));
      st.pairFrame.setAttribute('y', fmt(top));
      st.pairFrame.setAttribute('width', fmt(w));
      st.pairFrame.setAttribute('height', fmt(bot - top));
      st.pairFrame.setAttribute('opacity', fmt(opacity * 0.72));
    };

    const getWalkPos = (dist) => {
      const clamped = clamp(dist, 0, st.walkTotalLen);
      const nodes = st.walkNodes;
      const cum = st.walkCum;
      for (let i = 1; i < nodes.length; i++) {
        if (clamped <= cum[i]) {
          const span = cum[i] - cum[i - 1] || 1;
          const p = (clamped - cum[i - 1]) / span;
          return {
            x: lerp(nodes[i - 1].x, nodes[i].x, p),
            y: lerp(nodes[i - 1].y, nodes[i].y, p),
          };
        }
      }
      const last = nodes[nodes.length - 1];
      return { x: last.x, y: last.y };
    };

    // 1. Stems, dots & staircase enter within 0.45 s on first open
    const introOn = step === 1 && t < 0.55;
    for (let i = 0; i < st.n; i++) {
      const s = st.stems[i];
      const sp = introOn ? easeOut(clamp((t + 0.06 - i * 0.065) / 0.24, 0, 1)) : 1;
      s.el.setAttribute('y2', fmt(lerp(s.baseY, s.y, sp)));
      st.dots[i].setAttribute('opacity', fmt(sp));
      st.dots[i].setAttribute('r', fmt(lerp(3, 10, sp)));
    }
    st.staircase.setAttribute('opacity', introOn ? fmt(easeOut(seg(t, 0.14, 0.44))) : '1');

    // 2. Step-specific choreography
    let activeFramePiece = null;
    let activeFrameOp = 0;
    let activeFlipPiece = null;
    let activeFlipOp = 0;
    let cursorX = st.TAPE_X0;
    let totalStr = '–';
    let totalOp = 1;
    let underlineOp = 0;
    let walkerPos = null;
    let walkerOp = 0;
    let tapeWalkerX = st.TAPE_X0;
    let tapeWalkerOp = 0;

    // Default calm background walker (own rhythm ~4.8 s)
    const runAmbientWalker = (timeVal) => {
      const period = 4.8;
      const wc = timeVal % period;
      if (wc < 4.2) {
        const p = wc / 4.2;
        walkerPos = getWalkPos(p * st.walkTotalLen);
        walkerOp = Math.min(1, wc / 0.22, (4.2 - wc) / 0.28);
      } else {
        walkerPos = getWalkPos(st.walkTotalLen);
        walkerOp = 0;
      }
    };

    if (step === 1) {
      // Step 1: stems enter, arrows appear sequentially, negative arrows flip upward
      const T1 = 8.4;
      const c = u % T1;
      const resetFade = c > 7.8 ? 1 - ease(seg(c, 7.8, 8.4)) : 1;

      const windows = [
        { enter: [0.45, 0.85], flip: null, end: 1.35 },
        { enter: [1.35, 1.75], flip: [1.90, 2.55], end: 2.75 },
        { enter: [2.75, 3.15], flip: null, end: 3.65 },
        { enter: [3.65, 4.05], flip: [4.20, 4.85], end: 5.05 },
      ];

      for (let k = 0; k < st.pieces.length; k++) {
        const pc = st.pieces[k];
        const w = windows[k];
        const enterP = easeOut(seg(c, w.enter[0], w.enter[1]));
        let deg = pc.startDeg;
        let haloOp = 0;
        let traceOp = 0;
        let plateStroke = 'var(--sk-pale-border)';

        if (c >= w.enter[0] && c < w.end) {
          activeFramePiece = pc;
          activeFrameOp = Math.min(1, seg(c, w.enter[0], w.enter[0] + 0.16), seg(w.end, c, w.end - 0.16));
          haloOp = activeFrameOp;
          plateStroke = 'var(--sk-accent)';
        }

        if (w.flip) {
          const flipP = ease(seg(c, w.flip[0], w.flip[1]));
          deg = lerp(180, 0, flipP);
          traceOp = seg(c, w.flip[0] - 0.08, w.flip[0] + 0.12) * 0.9 * resetFade;
          if (c >= w.flip[0] - 0.12 && c <= w.flip[1] + 0.25) {
            activeFlipPiece = pc;
            activeFlipOp = Math.min(1, seg(c, w.flip[0] - 0.12, w.flip[0] + 0.06), seg(w.flip[1] + 0.25, c, w.flip[1] + 0.04));
          }
        } else {
          traceOp = enterP * 0.55 * resetFade;
        }

        // Slide bar gently upright alongside its pale trace once flipped? Keep centered!
        const op = enterP * resetFade;
        pc.traceGroup.setAttribute('opacity', fmt(traceOp));
        pc.traceRect.setAttribute('stroke', 'var(--sk-pale-border)');
        pc.traceRect.setAttribute('fill', 'var(--sk-pale)');
        pc.traceChev.setAttribute('stroke', 'var(--sk-pale-border)');

        pc.pieceGroup.setAttribute(
          'transform',
          'translate(' + fmt(pc.plotCx) + ' ' + fmt(pc.plotCy) + ') rotate(' + fmt(deg) + ')'
        );
        pc.pieceGroup.setAttribute('opacity', fmt(op));
        pc.pieceHalo.setAttribute('opacity', fmt(haloOp * resetFade));

        pc.labelGroup.setAttribute(
          'transform',
          'translate(' + fmt(pc.plotLabelX) + ' ' + fmt(pc.plotLabelY) + ')'
        );
        pc.labelGroup.setAttribute('opacity', fmt(op));
        pc.labelPlate.setAttribute('stroke', plateStroke);
      }

      totalStr = '–';
      totalOp = 1;
      underlineOp = 0;
      cursorX = st.TAPE_X0;
      runAmbientWalker(t);

    } else if (step === 2) {
      // Step 2: pieces flip if negative, turn 90°, fly end-to-end onto tape; total 7 returns to S
      const T2 = 9.6;
      const c = u % T2;
      const resetFade = c > 9.0 ? 1 - ease(seg(c, 9.0, 9.6)) : 1;

      const sched = [
        { hl: [0.10, 0.35], flip: null, fly: [0.35, 1.15] },
        { hl: [1.25, 1.45], flip: [1.45, 2.10], fly: [2.28, 3.05] },
        { hl: [3.15, 3.35], flip: null, fly: [3.35, 4.15] },
        { hl: [4.25, 4.45], flip: [4.45, 5.10], fly: [5.28, 6.00] },
      ];

      const lockTime = 6.00;
      const pulseWindow = c >= lockTime && c <= 6.85 ? Math.sin(seg(c, lockTime, 6.85) * Math.PI) : 0;

      for (let k = 0; k < st.pieces.length; k++) {
        const pc = st.pieces[k];
        const sc = sched[k];

        // Static pale trace always visible on staircase; softly pulses orange when 7 lands!
        pc.traceGroup.setAttribute('opacity', '0.95');
        if (pulseWindow > 0.08) {
          pc.traceRect.setAttribute('fill', 'var(--sk-accent-soft)');
          pc.traceRect.setAttribute('stroke', 'var(--sk-accent)');
          pc.traceChev.setAttribute('stroke', 'var(--sk-accent)');
        } else {
          pc.traceRect.setAttribute('fill', 'var(--sk-pale)');
          pc.traceRect.setAttribute('stroke', 'var(--sk-pale-border)');
          pc.traceChev.setAttribute('stroke', 'var(--sk-pale-border)');
        }

        let x = pc.plotCx;
        let y = pc.plotCy;
        let deg = pc.startDeg;
        let lx = pc.plotLabelX;
        let ly = pc.plotLabelY;
        let haloOp = 0;
        let plateStroke = 'var(--sk-pale-border)';
        let op = 1;

        if (c < sc.hl[0]) {
          // Waiting calmly on the plot
          op = c > 9.0 ? 1 : 1;
        } else if (c < sc.fly[0]) {
          // Highlighted (and flipping if downward)
          activeFramePiece = pc;
          activeFrameOp = 1;
          haloOp = 1;
          plateStroke = 'var(--sk-accent)';
          if (sc.flip) {
            const fp = ease(seg(c, sc.flip[0], sc.flip[1]));
            deg = lerp(180, 0, fp);
            if (c >= sc.flip[0] - 0.08 && c <= sc.flip[1] + 0.16) {
              activeFlipPiece = pc;
              activeFlipOp = Math.min(1, seg(c, sc.flip[0] - 0.08, sc.flip[0] + 0.06), seg(sc.flip[1] + 0.16, c, sc.flip[1]));
            }
          }
        } else if (c <= sc.fly[1]) {
          // Rotating 90° clockwise and arcing onto the tape
          const fp = ease(seg(c, sc.fly[0], sc.fly[1]));
          const ctrlX = (pc.plotCx + pc.tapeCx) / 2;
          const ctrlY = Math.min(pc.plotCy, pc.tapeCy) - (pc.k === 3 ? 28 : 48);
          const inv = 1 - fp;
          x = inv * inv * pc.plotCx + 2 * inv * fp * ctrlX + fp * fp * pc.tapeCx;
          y = inv * inv * pc.plotCy + 2 * inv * fp * ctrlY + fp * fp * pc.tapeCy;
          deg = lerp(0, 90, fp);
          lx = lerp(pc.plotLabelX, pc.tapeLabelX, fp);
          // Route the number plate above the settled plates, then lower it at its own slot.
          const rise = seg(lx, 1030, 1156);
          const landing = seg(lx, pc.tapeLabelX - 31, pc.tapeLabelX);
          ly = lerp(lerp(pc.plotLabelY, pc.tapeLabelY, fp), 370, rise * (1 - landing));
          haloOp = 1 - seg(fp, 0.78, 1.0);
          plateStroke = fp < 0.85 ? 'var(--sk-accent)' : 'var(--sk-pale-border)';
          activeFramePiece = pc;
          activeFrameOp = 1 - seg(fp, 0, 0.5);
        } else {
          // Settled end-to-end on the horizontal tape
          x = pc.tapeCx;
          y = pc.tapeCy;
          deg = 90;
          lx = pc.tapeLabelX;
          ly = pc.tapeLabelY;
          op = resetFade;
          haloOp = 0;
          plateStroke = 'var(--sk-pale-border)';
        }

        // Compute sliding cursor along the tape as pieces land
        if (c > sc.fly[0]) {
          const arrivalP = easeOut(seg(c, sc.fly[0] + (sc.fly[1] - sc.fly[0]) * 0.45, sc.fly[1]));
          const targetX = st.TAPE_X0 + pc.cumAfterUnits * st.PX_PER_UNIT;
          const prevX = st.TAPE_X0 + pc.cumBeforeUnits * st.PX_PER_UNIT;
          cursorX = Math.max(cursorX, lerp(prevX, targetX, arrivalP));
        }

        pc.pieceGroup.setAttribute(
          'transform',
          'translate(' + fmt(x) + ' ' + fmt(y) + ') rotate(' + fmt(deg) + ')'
        );
        pc.pieceGroup.setAttribute('opacity', fmt(op));
        pc.pieceHalo.setAttribute('opacity', fmt(haloOp * resetFade));

        pc.labelGroup.setAttribute(
          'transform',
          'translate(' + fmt(lx) + ' ' + fmt(ly) + ')'
        );
        pc.labelGroup.setAttribute('opacity', fmt(c < sc.hl[0] ? 1 : op));
        pc.labelPlate.setAttribute('stroke', plateStroke);
      }

      if (c > 9.0) {
        cursorX = lerp(st.TAPE_X_END, st.TAPE_X0, ease(seg(c, 9.0, 9.6)));
      }

      if (c >= lockTime && c <= 9.0) {
        totalStr = String(st.totalWL);
        underlineOp = Math.min(1, easeOut(seg(c, lockTime, lockTime + 0.25)));
        totalOp = 1;
        // Companion bright dot runs along straightened tape during the hold
        const tp = (c - lockTime) / 2.6;
        if (tp <= 1) {
          tapeWalkerX = lerp(st.TAPE_X0, st.TAPE_X_END, ease(tp));
          tapeWalkerOp = Math.min(1, seg(tp, 0, 0.08), seg(1, tp, 0.90));
        }
      } else if (c > 9.0) {
        totalStr = String(st.totalWL);
        totalOp = resetFade;
        underlineOp = resetFade;
        if (c > 9.52) totalStr = '–';
      } else {
        totalStr = '–';
        totalOp = 1;
        underlineOp = 0;
      }

      runAmbientWalker(t);

    } else {
      // Step 3: Remember — S replays in sync with the arrows joining end to end again
      const T3 = 9.8;
      const c = u % T3;
      const resetFade = c > 9.1 ? 1 - ease(seg(c, 9.1, 9.8)) : 1;

      const replay = [
        { h: [0.00, 0.30], v: [0.30, 0.60], flip: null, fly: [0.60, 1.30] },
        { h: [1.30, 1.60], v: [1.60, 1.88], flip: [1.88, 2.48], fly: [2.56, 3.22] },
        { h: [3.22, 3.52], v: [3.52, 3.92], flip: null, fly: [3.92, 4.62] },
        { h: [4.62, 4.92], v: [4.92, 5.18], flip: [5.18, 5.72], fly: [5.80, 6.40] },
      ];
      const lockTime = 6.40;

      // Synced plot walker dot tracks horizontal shelf -> vertical difference step
      let walkingSynced = false;
      for (let k = 0; k < replay.length; k++) {
        const rp = replay[k];
        const xPrev = st.sampleX(k);
        const xCurr = st.sampleX(k + 1);
        const yPrev = st.valueY(st.S[k]);
        const yCurr = st.valueY(st.S[k + 1]);
        if (c >= rp.h[0] && c <= rp.h[1]) {
          const p = ease(seg(c, rp.h[0], rp.h[1]));
          walkerPos = { x: lerp(xPrev, xCurr, p), y: yPrev };
          walkerOp = 1;
          walkingSynced = true;
          break;
        }
        if (c > rp.h[1] && c <= rp.v[1]) {
          const p = ease(seg(c, rp.v[0], rp.v[1]));
          walkerPos = { x: xCurr, y: lerp(yPrev, yCurr, p) };
          walkerOp = 1;
          walkingSynced = true;
          break;
        }
        if (k < replay.length - 1 && c > rp.v[1] && c < replay[k + 1].h[0]) {
          walkerPos = { x: xCurr, y: yCurr };
          walkerOp = 1;
          walkingSynced = true;
          break;
        }
      }
      if (!walkingSynced) {
        // During the 2.7 s hold, gently patrol along S again
        if (c >= lockTime && c < 9.1) {
          const holdP = (c - lockTime) / (9.1 - lockTime);
          walkerPos = getWalkPos(holdP * st.walkTotalLen);
          walkerOp = Math.min(1, seg(holdP, 0, 0.08), seg(1, holdP, 0.90));
          tapeWalkerX = lerp(st.TAPE_X0, st.TAPE_X_END, holdP);
          tapeWalkerOp = walkerOp;
        } else {
          walkerPos = { x: st.sampleX(st.n - 1), y: st.valueY(st.S[st.n - 1]) };
          walkerOp = 0;
        }
      }

      const pulseWindow = c >= lockTime && c <= 7.15 ? Math.sin(seg(c, lockTime, 7.15) * Math.PI) : 0;

      for (let k = 0; k < st.pieces.length; k++) {
        const pc = st.pieces[k];
        const rp = replay[k];

        pc.traceGroup.setAttribute('opacity', '0.95');
        if (pulseWindow > 0.08) {
          pc.traceRect.setAttribute('fill', 'var(--sk-accent-soft)');
          pc.traceRect.setAttribute('stroke', 'var(--sk-accent)');
          pc.traceChev.setAttribute('stroke', 'var(--sk-accent)');
        } else {
          pc.traceRect.setAttribute('fill', 'var(--sk-pale)');
          pc.traceRect.setAttribute('stroke', 'var(--sk-pale-border)');
          pc.traceChev.setAttribute('stroke', 'var(--sk-pale-border)');
        }

        let x = pc.plotCx;
        let y = pc.plotCy;
        let deg = pc.startDeg;
        let lx = pc.plotLabelX;
        let ly = pc.plotLabelY;
        let haloOp = 0;
        let plateStroke = 'var(--sk-pale-border)';
        let op = 1;

        if (c < rp.v[0]) {
          op = 0.28; // pale waiting preview before walker climbs/descends
        } else if (c <= rp.v[1]) {
          op = easeOut(seg(c, rp.v[0], rp.v[0] + 0.14));
          activeFramePiece = pc;
          activeFrameOp = 1;
          haloOp = 1;
          plateStroke = 'var(--sk-accent)';
        } else if (c < rp.fly[0]) {
          op = 1;
          activeFramePiece = pc;
          activeFrameOp = 1;
          haloOp = 1;
          plateStroke = 'var(--sk-accent)';
          if (rp.flip) {
            const fp = ease(seg(c, rp.flip[0], rp.flip[1]));
            deg = lerp(180, 0, fp);
            if (c >= rp.flip[0] - 0.06 && c <= rp.flip[1] + 0.12) {
              activeFlipPiece = pc;
              activeFlipOp = Math.min(1, seg(c, rp.flip[0] - 0.06, rp.flip[0] + 0.06), seg(rp.flip[1] + 0.12, c, rp.flip[1]));
            }
          }
        } else if (c <= rp.fly[1]) {
          const fp = ease(seg(c, rp.fly[0], rp.fly[1]));
          const ctrlX = (pc.plotCx + pc.tapeCx) / 2;
          const ctrlY = Math.min(pc.plotCy, pc.tapeCy) - (pc.k === 3 ? 28 : 48);
          const inv = 1 - fp;
          x = inv * inv * pc.plotCx + 2 * inv * fp * ctrlX + fp * fp * pc.tapeCx;
          y = inv * inv * pc.plotCy + 2 * inv * fp * ctrlY + fp * fp * pc.tapeCy;
          deg = lerp(0, 90, fp);
          lx = lerp(pc.plotLabelX, pc.tapeLabelX, fp);
          // Route the number plate above the settled plates, then lower it at its own slot.
          const rise = seg(lx, 1030, 1156);
          const landing = seg(lx, pc.tapeLabelX - 31, pc.tapeLabelX);
          ly = lerp(lerp(pc.plotLabelY, pc.tapeLabelY, fp), 370, rise * (1 - landing));
          haloOp = 1 - seg(fp, 0.78, 1.0);
          plateStroke = fp < 0.85 ? 'var(--sk-accent)' : 'var(--sk-pale-border)';
          activeFramePiece = pc;
          activeFrameOp = 1 - seg(fp, 0, 0.5);
        } else {
          x = pc.tapeCx;
          y = pc.tapeCy;
          deg = 90;
          lx = pc.tapeLabelX;
          ly = pc.tapeLabelY;
          op = resetFade;
          haloOp = 0;
          plateStroke = 'var(--sk-pale-border)';
        }

        if (c > rp.fly[0]) {
          const arrivalP = easeOut(seg(c, rp.fly[0] + (rp.fly[1] - rp.fly[0]) * 0.45, rp.fly[1]));
          const targetX = st.TAPE_X0 + pc.cumAfterUnits * st.PX_PER_UNIT;
          const prevX = st.TAPE_X0 + pc.cumBeforeUnits * st.PX_PER_UNIT;
          cursorX = Math.max(cursorX, lerp(prevX, targetX, arrivalP));
        }

        pc.pieceGroup.setAttribute(
          'transform',
          'translate(' + fmt(x) + ' ' + fmt(y) + ') rotate(' + fmt(deg) + ')'
        );
        pc.pieceGroup.setAttribute('opacity', fmt(op));
        pc.pieceHalo.setAttribute('opacity', fmt(haloOp * resetFade));

        pc.labelGroup.setAttribute(
          'transform',
          'translate(' + fmt(lx) + ' ' + fmt(ly) + ')'
        );
        pc.labelGroup.setAttribute('opacity', fmt(c < rp.v[0] ? 0.25 : op));
        pc.labelPlate.setAttribute('stroke', plateStroke);
      }

      if (c > 9.1) {
        cursorX = lerp(st.TAPE_X_END, st.TAPE_X0, ease(seg(c, 9.1, 9.8)));
      }

      totalStr = String(st.totalWL);
      totalOp = 1;
      underlineOp = c >= lockTime && c <= 9.1 ? 1 : 0.35 + pulseWindow * 0.65;
    }

    // Apply shared outputs
    setPairFrame(activeFramePiece, activeFrameOp);
    setFlipArc(activeFlipPiece, activeFlipOp);
    st.cursor.setAttribute('transform', 'translate(' + fmt(cursorX) + ' 0)');

    if (st.workedLine) {
    }
    setTotal(totalStr);
    st.totalText.setAttribute('opacity', fmt(totalOp));
    st.totalUnderline.setAttribute('opacity', fmt(underlineOp));

    if (walkerPos && walkerOp > 0.01) {
      st.walker.setAttribute('transform', 'translate(' + fmt(walkerPos.x) + ' ' + fmt(walkerPos.y) + ')');
      st.walker.setAttribute('opacity', fmt(walkerOp));
    } else {
      st.walker.setAttribute('opacity', '0');
    }

    if (tapeWalkerOp > 0.01) {
      st.tapeWalker.setAttribute('transform', 'translate(' + fmt(tapeWalkerX) + ' ' + fmt(st.TAPE_Y) + ')');
      st.tapeWalker.setAttribute('opacity', fmt(tapeWalkerOp));
    } else {
      st.tapeWalker.setAttribute('opacity', '0');
    }
  },

  dispose() {
    this._state = { ready: false };
  },
});

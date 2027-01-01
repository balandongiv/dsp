Scene.register('waveform-length-signal', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#waveform-length-signal-' + id);

    function el(tag, attrs, parent) {
      const node = document.createElementNS(NS, tag);
      if (attrs) {
        for (const k in attrs) node.setAttribute(k, String(attrs[k]));
      }
      if (parent) parent.appendChild(node);
      return node;
    }

    if (typeof Signals === 'undefined' || !Signals.S) {
      this._ready = false;
      return;
    }

    const S = Signals.S.slice();
    const N = S.length;
    const OFFSET = 4;
    const diffs = [];
    const cum = [];
    let acc = 0;
    for (let i = 0; i < N - 1; i++) {
      const d = Math.abs(S[i + 1] - S[i]);
      diffs.push(d);
      acc += d;
      cum.push(acc);
    }
    const totalLen = acc;

    // Shared coordinate mapping functions (exact 1:1 scale: 37 px per m/s²)
    const PLOT_LEFT = 244;
    const PLOT_RIGHT = 1150;
    const PLOT_BOTTOM = 739;
    const UNIT = 37;
    const X_START = 330;
    const X_STEP = 190;
    const DIFF_DX = -26; // vertical difference arrow offset just left of next stem

    const xOf = (i) => X_START + i * X_STEP;
    const yOf = (v) => PLOT_BOTTOM - v * UNIT;

    const BAR_X = 1280;
    const BAR_H = 46;
    const BAR_Y_TOP = 472;
    const BAR_Y_BOT = 588;

    // Update finish line position from computed totalLen
    const finishX = BAR_X + totalLen * UNIT;
    const finishLine = q('finish-line');
    const finishDotTop = q('finish-dot-top');
    const finishDotBot = q('finish-dot-bot');
    finishLine.setAttribute('x1', finishX);
    finishLine.setAttribute('x2', finishX);
    finishDotTop.setAttribute('cx', finishX);
    finishDotBot.setAttribute('cx', finishX);

    const totalLiftedEl = q('total-lifted');
    const totalBaseEl = q('total-base');
    totalLiftedEl.setAttribute('x', finishX + 35);
    totalBaseEl.setAttribute('x', finishX + 35);

    // Build gridlines & ticks (Y: 0, 3, 6, 9; X: 1..N)
    const gridG = q('grid');
    const ticksG = q('ticks');
    [0, 3, 6, 9].forEach((val) => {
      const y = yOf(val);
      if (val > 0) {
        el('line', {
          x1: PLOT_LEFT, y1: y, x2: PLOT_RIGHT, y2: y,
          stroke: 'var(--sk-pale-border)', 'stroke-width': 2,
          'stroke-dasharray': '6 6'
        }, gridG);
      }
      el('line', {
        x1: PLOT_LEFT - 10, y1: y, x2: PLOT_LEFT, y2: y,
        stroke: 'var(--sk-navy)', 'stroke-width': 3.5, 'stroke-linecap': 'round'
      }, ticksG);
      const t = el('text', {
        x: PLOT_LEFT - 28, y: y,
        'text-anchor': 'end', 'dominant-baseline': 'central',
        'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
        fill: 'var(--sk-navy)'
      }, ticksG);
      t.textContent = String(val);
    });

    for (let i = 0; i < N; i++) {
      const x = xOf(i);
      el('line', {
        x1: x, y1: PLOT_BOTTOM, x2: x, y2: PLOT_BOTTOM + 10,
        stroke: 'var(--sk-navy)', 'stroke-width': 3.5, 'stroke-linecap': 'round'
      }, ticksG);
      const t = el('text', {
        x: x, y: PLOT_BOTTOM + 52,
        'text-anchor': 'middle',
        'font-family': 'inherit', 'font-size': 40, 'font-weight': 650,
        fill: 'var(--sk-navy)'
      }, ticksG);
      t.textContent = String(i + 1);
    }

    // Helper to build a trace (base S in blue, or lifted S+4 in amber)
    function buildTrace(container, isLifted) {
      const strokeMain = isLifted ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
      const fillSoft = isLifted ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)';
      const stemStroke = isLifted ? 'var(--sk-accent)' : 'var(--sk-blue-line)';
      const baseY = yOf(0);

      const stems = [];
      const dots = [];
      const treads = [];
      const diffPieces = [];

      // Stems
      for (let i = 0; i < N; i++) {
        const x = xOf(i);
        const y = yOf(S[i]);
        const stem = el('line', {
          x1: x, y1: baseY, x2: x, y2: y,
          stroke: stemStroke, 'stroke-width': 4, 'stroke-linecap': 'round',
          opacity: isLifted ? 0.55 : 0.65
        }, container);
        stems.push(stem);
      }

      // Stair treads & vertical difference pieces (arrows)
      for (let i = 0; i < N - 1; i++) {
        const x0 = xOf(i);
        const x1 = xOf(i + 1);
        const ax = x1 + DIFF_DX;
        const y0 = yOf(S[i]);
        const y1 = yOf(S[i + 1]);
        const topY = Math.min(y0, y1);
        const h = Math.abs(y1 - y0);
        const goingUp = S[i + 1] > S[i];

        // Horizontal stair tread from dot i to arrow column, plus short connector to dot i+1
        const tread = el('path', {
          d: `M ${x0} ${y0} L ${ax} ${y0} M ${ax} ${y1} L ${x1} ${y1}`,
          fill: 'none', stroke: strokeMain, 'stroke-width': 3,
          'stroke-dasharray': '7 5', 'stroke-linecap': 'round'
        }, container);
        treads.push(tread);

        // Vertical difference piece (pill + directional arrowhead)
        const dg = el('g', {}, container);
        el('rect', {
          x: ax - 9, y: topY, width: 18, height: h, rx: 5,
          fill: fillSoft, stroke: strokeMain, 'stroke-width': 3.5, 'stroke-linejoin': 'round'
        }, dg);

        // Directional chevron inside the difference piece
        const midY = topY + h / 2;
        const dir = goingUp ? -1 : 1;
        el('path', {
          d: `M ${ax - 5} ${midY - dir * 3} L ${ax} ${midY + dir * 5} L ${ax + 5} ${midY - dir * 3}`,
          fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
          'stroke-linecap': 'round', 'stroke-linejoin': 'round'
        }, dg);

        diffPieces.push(dg);
      }

      // Sample dots on top
      for (let i = 0; i < N; i++) {
        const dot = el('circle', {
          cx: xOf(i), cy: yOf(S[i]), r: 10,
          fill: isLifted ? 'var(--sk-accent)' : 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)', 'stroke-width': 3.5
        }, container);
        dots.push(dot);
      }

      return { stems, dots, treads, diffPieces };
    }

    const baseTrace = buildTrace(q('trace-base'), false);
    const liftedTrace = buildTrace(q('trace-lifted'), true);

    // Dashed vertical guides joining each blue difference piece to its amber twin
    const guidesG = q('pair-guides');
    const pairGuides = [];
    for (let i = 0; i < N - 1; i++) {
      const ax = xOf(i + 1) + DIFF_DX;
      const topBase = Math.min(yOf(S[i]), yOf(S[i + 1]));
      const line = el('line', {
        x1: ax, y1: topBase, x2: ax, y2: topBase,
        stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
        'stroke-dasharray': '6 6', 'stroke-linecap': 'round',
        opacity: 0
      }, guidesG);
      pairGuides.push(line);
    }

    // Build horizontal stacked bar segments & flying pieces
    function buildBarAndFlyers(barContainer, flyerContainer, barCenterY, isLifted) {
      const fillCol = isLifted ? 'var(--sk-accent)' : 'var(--sk-blue-mid)';
      const fillSoft = isLifted ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)';
      const segs = [];
      const flyers = [];
      let cursorX = BAR_X;

      for (let i = 0; i < N - 1; i++) {
        const w = diffs[i] * UNIT;
        const seg = el('rect', {
          x: cursorX, y: barCenterY - BAR_H / 2,
          width: w, height: BAR_H, rx: 6,
          fill: i % 2 === 0 ? fillCol : fillSoft,
          stroke: 'var(--sk-navy)', 'stroke-width': 3.5, 'stroke-linejoin': 'round',
          opacity: 0
        }, barContainer);
        segs.push({ node: seg, x: cursorX, w: w, cx: cursorX + w / 2 });

        // Flying piece centered at (0,0), vertical orientation initially (width 18, height w)
        const fg = el('g', { opacity: 0 }, flyerContainer);
        const fRect = el('rect', {
          x: -9, y: -w / 2, width: 18, height: w, rx: 5,
          fill: i % 2 === 0 ? fillCol : fillSoft,
          stroke: 'var(--sk-navy)', 'stroke-width': 3.5, 'stroke-linejoin': 'round'
        }, fg);
        flyers.push({ g: fg, rect: fRect, len: w });

        cursorX += w;
      }
      return { segs, flyers };
    }

    const flyersG = q('flyers');
    const barLifted = buildBarAndFlyers(q('bar-lifted'), flyersG, BAR_Y_TOP, true);
    const barBase = buildBarAndFlyers(q('bar-base'), flyersG, BAR_Y_BOT, false);

    this._ready = true;
    this._state = {
      S, N, OFFSET, diffs, cum, totalLen,
      UNIT, xOf, yOf, DIFF_DX,
      BAR_H, BAR_Y_TOP, BAR_Y_BOT,
      baseTrace, liftedTrace, pairGuides,
      barLifted, barBase,
      liftPlatformG: q('lift-platform'),
      liftedTraceG: q('trace-lifted'),
      cableEl: q('cable'),
      pulleyG: q('pulley'),
      finishLine, finishDotTop, finishDotBot,
      totalLiftedEl, totalBaseEl,
      step: 1
    };
  },

  step(n, api) {
    if (!this._ready) return;
    this._state.step = n;
  },

  draw(api, t, dt) {
    if (!this._ready) return;
    const st = this._state;
    const {
      S, N, OFFSET, diffs, cum, totalLen,
      UNIT, xOf, yOf, DIFF_DX,
      BAR_H, BAR_Y_TOP, BAR_Y_BOT,
      baseTrace, liftedTrace, pairGuides,
      barLifted, barBase,
      liftPlatformG, liftedTraceG, cableEl, pulleyG,
      finishLine, finishDotTop, finishDotBot,
      totalLiftedEl, totalBaseEl
    } = st;

    const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
    const easeOutCubic = (x) => 1 - Math.pow(1 - x, 3);
    const easeInOutCubic = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

    const step = st.step;
    const elapsed = Math.max(0, t - (api.stepStarted || 0));

    // Determine current lift offset (0..4) and sample/beat progress
    let curOffset = OFFSET;
    let sampleProg = [1, 1, 1, 1, 1];     // 0..1 visibility of each sample i
    let diffProg = [1, 1, 1, 1];          // 0..1 visibility of vertical diff i
    let flyProg = [1, 1, 1, 1];           // 0 = not launched, 0..1 = flying, 1 = landed
    let landedCount = N - 1;
    let guideAlpha = 0.7;
    let finishPulse = 0;

    if (step === 1) {
      // Step 1: Both traces at their positions (S at 0, S+4 at +4), fill beat-by-beat,
      // flying pieces feed into separate live totals; hold >= 3 s at 7.
      const CYCLE = 7.8;
      // Offset phase by +0.35 s so data are visibly entering within 0.5 s of slide open
      const p = (elapsed + 0.35) % CYCLE;
      curOffset = OFFSET;

      if (p < 7.1) {
        sampleProg[0] = easeOutCubic(clamp01(p / 0.35));
        landedCount = 0;
        for (let i = 0; i < N - 1; i++) {
          const beatStart = 0.45 + i * 0.85;
          const sp = easeOutCubic(clamp01((p - beatStart) / 0.32));
          sampleProg[i + 1] = sp;
          diffProg[i] = easeOutCubic(clamp01((p - (beatStart + 0.12)) / 0.25));
          const fp = clamp01((p - (beatStart + 0.32)) / 0.48);
          flyProg[i] = fp;
          if (fp >= 1) landedCount = i + 1;
        }
        guideAlpha = 0.55;
        if (p > 3.85 && p < 7.1) {
          finishPulse = 0.5 + 0.5 * Math.sin((p - 3.85) * 4.2);
        }
      } else {
        // Smooth fade-out reset (7.1..7.8 s)
        const fade = 1 - easeInOutCubic((p - 7.1) / 0.7);
        for (let i = 0; i < N; i++) sampleProg[i] = fade;
        for (let i = 0; i < N - 1; i++) {
          diffProg[i] = fade;
          flyProg[i] = fade > 0.05 ? 1 : 0;
        }
        landedCount = fade > 0.3 ? N - 1 : 0;
        guideAlpha = 0.55 * fade;
      }
    } else if (step === 2) {
      // Step 2: Amber trace lifts smoothly from 0 up to +4 with all 4 vertical arrows
      // rigidly attached, dashed vertical guides stretching between pairs; hold 3 s at +4.
      const CYCLE = 8.0;
      const p = elapsed % CYCLE;
      if (p < 0.7) {
        curOffset = 0;
      } else if (p < 3.1) {
        curOffset = OFFSET * easeInOutCubic((p - 0.7) / 2.4);
      } else if (p < 6.1) {
        curOffset = OFFSET;
        finishPulse = 0.5 + 0.5 * Math.sin((p - 3.1) * 3.8);
      } else if (p < 7.6) {
        curOffset = OFFSET * (1 - easeInOutCubic((p - 6.1) / 1.5));
      } else {
        curOffset = 0;
      }
      guideAlpha = clamp01(curOffset / 1.2) * 0.85;
      landedCount = N - 1;
    } else {
      // Step 3: The 5 stems travel through both aligned frames again and totals settle
      // together at 7; gentle continuous motion on pulley/finish line; hold >= 3 s.
      const CYCLE = 8.2;
      const p = elapsed % CYCLE;
      // Subtle mechanical breath on the lift platform (+/- 0.04 units) while held at +4
      curOffset = OFFSET + 0.04 * Math.sin(t * 1.6);

      if (p < 7.4) {
        sampleProg[0] = easeOutCubic(clamp01(p / 0.35));
        landedCount = 0;
        for (let i = 0; i < N - 1; i++) {
          const beatStart = 0.45 + i * 0.9;
          const sp = easeOutCubic(clamp01((p - beatStart) / 0.34));
          sampleProg[i + 1] = sp;
          diffProg[i] = easeOutCubic(clamp01((p - (beatStart + 0.12)) / 0.26));
          const fp = clamp01((p - (beatStart + 0.34)) / 0.5);
          flyProg[i] = fp;
          if (fp >= 1) landedCount = i + 1;
        }
        guideAlpha = 0.75;
        if (p > 4.05 && p < 7.4) {
          finishPulse = 0.5 + 0.5 * Math.sin((p - 4.05) * 4.0);
        }
      } else {
        const fade = 1 - easeInOutCubic((p - 7.4) / 0.8);
        for (let i = 0; i < N; i++) sampleProg[i] = fade;
        for (let i = 0; i < N - 1; i++) {
          diffProg[i] = fade;
          flyProg[i] = fade > 0.05 ? 1 : 0;
        }
        landedCount = fade > 0.3 ? N - 1 : 0;
        guideAlpha = 0.75 * fade;
      }
    }

    // Apply lift transform to platform, lifted trace, hoist cable, and rotating pulley
    const liftPx = curOffset * UNIT;
    liftPlatformG.setAttribute('transform', `translate(0 ${(-liftPx).toFixed(2)})`);
    liftedTraceG.setAttribute('transform', `translate(0 ${(-liftPx).toFixed(2)})`);

    // Cable connects pulley center (404) down to carriage shackle (712 - liftPx)
    cableEl.setAttribute('y2', (712 - liftPx).toFixed(2));
    const pulleyDeg = (liftPx / 16) * (180 / Math.PI);
    pulleyG.setAttribute('transform', `translate(1191 404) rotate(${pulleyDeg.toFixed(1)})`);

    // Update both traces (stems, dots, stair treads, vertical difference pieces)
    const baseY = yOf(0);
    for (let i = 0; i < N; i++) {
      const sp = sampleProg[i];
      const targetY = yOf(S[i]);
      const curY = baseY + (targetY - baseY) * sp;
      const dotR = 10 * sp;

      baseTrace.stems[i].setAttribute('y2', curY.toFixed(2));
      baseTrace.stems[i].setAttribute('opacity', (0.65 * sp).toFixed(2));
      baseTrace.dots[i].setAttribute('cy', curY.toFixed(2));
      baseTrace.dots[i].setAttribute('r', dotR.toFixed(2));

      liftedTrace.stems[i].setAttribute('y2', curY.toFixed(2));
      liftedTrace.stems[i].setAttribute('opacity', (0.55 * sp).toFixed(2));
      liftedTrace.dots[i].setAttribute('cy', curY.toFixed(2));
      liftedTrace.dots[i].setAttribute('r', dotR.toFixed(2));
    }

    // Update treads, difference pieces, dashed pair guides, flyers, and bar segments
    for (let i = 0; i < N - 1; i++) {
      const dp = diffProg[i];
      const fp = flyProg[i];
      const y0 = yOf(S[i]);
      const y1 = yOf(S[i + 1]);
      const topBase = Math.min(y0, y1);
      const botBase = Math.max(y0, y1);
      const midBase = (topBase + botBase) / 2;
      const ax = xOf(i + 1) + DIFF_DX;

      baseTrace.treads[i].setAttribute('opacity', (0.85 * dp).toFixed(2));
      liftedTrace.treads[i].setAttribute('opacity', (0.85 * dp).toFixed(2));
      baseTrace.diffPieces[i].setAttribute('opacity', dp.toFixed(2));
      liftedTrace.diffPieces[i].setAttribute('opacity', dp.toFixed(2));

      // Dashed vertical guide joining bottom of lifted piece to top of base piece
      const liftedBot = botBase - liftPx;
      const gVis = dp * guideAlpha * (liftedBot < topBase - 4 ? 1 : 0);
      pairGuides[i].setAttribute('y1', topBase.toFixed(2));
      pairGuides[i].setAttribute('y2', liftedBot.toFixed(2));
      pairGuides[i].setAttribute('opacity', gVis.toFixed(2));

      // Horizontal bar segments & flying pieces
      const segBase = barBase.segs[i];
      const segLifted = barLifted.segs[i];
      const flyBase = barBase.flyers[i];
      const flyLifted = barLifted.flyers[i];

      if (fp <= 0) {
        segBase.node.setAttribute('opacity', '0');
        segLifted.node.setAttribute('opacity', '0');
        flyBase.g.setAttribute('opacity', '0');
        flyLifted.g.setAttribute('opacity', '0');
      } else if (fp < 1) {
        segBase.node.setAttribute('opacity', '0');
        segLifted.node.setAttribute('opacity', '0');

        const e = easeInOutCubic(fp);
        const arc = Math.sin(fp * Math.PI) * 34;
        const deg = 90 * e;
        const wNow = 18 + (BAR_H - 18) * e;

        // Base (blue) flyer
        const bx = ax + (segBase.cx - ax) * e;
        const by = midBase + (BAR_Y_BOT - midBase) * e - arc;
        flyBase.g.setAttribute('opacity', '1');
        flyBase.g.setAttribute('transform', `translate(${bx.toFixed(1)} ${by.toFixed(1)}) rotate(${deg.toFixed(1)})`);
        flyBase.rect.setAttribute('x', (-wNow / 2).toFixed(1));
        flyBase.rect.setAttribute('width', wNow.toFixed(1));

        // Lifted (amber) flyer
        const midLifted = midBase - liftPx;
        const lx = ax + (segLifted.cx - ax) * e;
        const ly = midLifted + (BAR_Y_TOP - midLifted) * e - arc;
        flyLifted.g.setAttribute('opacity', '1');
        flyLifted.g.setAttribute('transform', `translate(${lx.toFixed(1)} ${ly.toFixed(1)}) rotate(${deg.toFixed(1)})`);
        flyLifted.rect.setAttribute('x', (-wNow / 2).toFixed(1));
        flyLifted.rect.setAttribute('width', wNow.toFixed(1));
      } else {
        // Landed in bar
        const segAlpha = step === 2 ? 1 : dp;
        segBase.node.setAttribute('opacity', segAlpha.toFixed(2));
        segLifted.node.setAttribute('opacity', segAlpha.toFixed(2));
        flyBase.g.setAttribute('opacity', '0');
        flyLifted.g.setAttribute('opacity', '0');
      }
    }

    // Update live calculated total readouts ("–" until first piece lands)
    const labelStr = landedCount > 0 ? String(cum[landedCount - 1]) : '–';
    if (totalBaseEl.textContent !== labelStr) totalBaseEl.textContent = labelStr;
    if (totalLiftedEl.textContent !== labelStr) totalLiftedEl.textContent = labelStr;

    // Subtle alive emphasis on common finish line when totals reach 7
    const dotR = 6 + finishPulse * 2.5;
    finishDotTop.setAttribute('r', dotR.toFixed(2));
    finishDotBot.setAttribute('r', dotR.toFixed(2));
    finishLine.setAttribute('opacity', (0.65 + finishPulse * 0.35).toFixed(2));
  },

  dispose() {
    this._ready = false;
    this._state = null;
  }
});

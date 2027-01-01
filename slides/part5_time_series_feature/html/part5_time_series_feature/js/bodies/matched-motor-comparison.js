Scene.register('matched-motor-comparison', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const P = 'matched-motor-comparison-';
    const q = (id) => api.slide.querySelector('#' + P + id);

    const X_LEFT = 440;
    const X_RIGHT = 1320;
    const PLOT_W = X_RIGHT - X_LEFT; // 880 px
    const COL_STEP = 2;              // 2 px per column
    const NUM_COLS = Math.floor(PLOT_W / COL_STEP); // 440 columns
    const STRIP_CY = [442, 518, 594];
    const AMP_PX = 28;               // usable half-height inside 68 px strip

    const CYCLE = 8.5;               // 8.5 s total cycle
    const FILL_DUR = 4.25;           // 4.25 s fill (exact half cycle for seamless clock)
    const TRANSFER_DUR = 0.6;        // 0.6 s pulse transfer into summary slots
    const RETURN_START = 7.95;       // 3.1 s hold (4.85..7.95), then 0.55 s return
    const RETURN_DUR = CYCLE - RETURN_START;

    const state = {
      hasData: false,
      step: 1,
      stepStarted: 0,
      lastWidth: -1,
      summariesShown: null,
      lastStepVisual: -1,
      X_LEFT,
      X_RIGHT,
      PLOT_W,
      COL_STEP,
      NUM_COLS,
      STRIP_CY,
      AMP_PX,
      CYCLE,
      FILL_DUR,
      TRANSFER_DUR,
      RETURN_START,
      RETURN_DUR,
      yScale: 1,
      records: [],
      colLastY: [[], [], []],
      features: [],
      dom: {
        drumTeeth: q('drum-teeth'),
        clockRotor: q('clock-rotor'),
        shaftStripes: q('shaft-stripes'),
        rollerLines: [0, 1, 2].map((i) => {
          const g = q('roller-' + i);
          return g ? g.querySelector('line') : null;
        }),
        grids: [0, 1, 2].map((i) => q('grid-' + i)),
        traces: [0, 1, 2].map((i) => q('trace-' + i)),
        reveals: [0, 1, 2].map((i) => q('reveal-' + i)),
        penCarriage: q('pen-carriage'),
        pens: [0, 1, 2].map((i) => q('pen-' + i)),
        gateLeftLine: q('gate-left') ? q('gate-left').querySelector('line') : null,
        gateRightLine: q('gate-right') ? q('gate-right').querySelector('line') : null,
        windowArrow: q('window-arrow'),
        windowLabelGroup: q('window-label-group'),
        divisionGroup: q('division-group'),
        tokenCount: q('token-count'),
        tokenRate: q('token-rate'),
        tick0: q('tick-0'),
        tick1: q('tick-1'),
        tick2: q('tick-2'),
        transfers: [0, 1, 2].map((i) => q('transfer-' + i)),
        slots: [0, 1, 2].map((r) => ({
          rms: q('slot-' + r + '-rms'),
          k: q('slot-' + r + '-k'),
          cf: q('slot-' + r + '-cf'),
        })),
        vals: [0, 1, 2].map((r) => ({
          rms: q('val-' + r + '-rms'),
          k: q('val-' + r + '-k'),
          cf: q('val-' + r + '-cf'),
        })),
      },
    };

    // Build helical rotation stripes inside the vertical common shaft
    if (state.dom.shaftStripes) {
      state.dom.shaftStripes.textContent = '';
      for (let y = 402; y <= 638; y += 20) {
        const line = document.createElementNS(NS, 'line');
        line.setAttribute('x1', '294');
        line.setAttribute('y1', String(y));
        line.setAttribute('x2', '314');
        line.setAttribute('y2', String(y - 12));
        line.setAttribute('stroke', 'var(--sk-blue-line)');
        line.setAttribute('stroke-width', '3');
        line.setAttribute('stroke-linecap', 'round');
        state.dom.shaftStripes.appendChild(line);
      }
    }

    // Build light 0.1 s time-grid lines inside each strip
    for (let r = 0; r < 3; r++) {
      const grid = state.dom.grids[r];
      if (!grid) continue;
      grid.textContent = '';
      const yTop = STRIP_CY[r] - 34;
      const yBot = STRIP_CY[r] + 34;
      for (let i = 1; i < 10; i++) {
        const gx = X_LEFT + i * (PLOT_W / 10);
        const line = document.createElementNS(NS, 'line');
        line.setAttribute('x1', gx.toFixed(1));
        line.setAttribute('y1', String(yTop));
        line.setAttribute('x2', gx.toFixed(1));
        line.setAttribute('y2', String(yBot));
        line.setAttribute('stroke', 'var(--sk-pale)');
        line.setAttribute('stroke-width', i === 5 ? '2.5' : '1.8');
        grid.appendChild(line);
      }
    }

    // Without Signals, do not invent fallback data
    if (
      typeof Signals === 'undefined' ||
      !Signals ||
      !Signals.healthy ||
      !Signals.early ||
      !Signals.clipped
    ) {
      this._s = state;
      return;
    }

    const records = [Signals.healthy, Signals.early, Signals.clipped];
    state.records = records;

    // Shared vertical amplitude scale across all three records
    let globalMax = 0;
    for (let r = 0; r < 3; r++) {
      const arr = records[r];
      for (let i = 0; i < arr.length; i++) {
        const a = Math.abs(arr[i]);
        if (a > globalMax) globalMax = a;
      }
    }
    state.yScale = globalMax > 0 ? AMP_PX / globalMax : 1;

    const indexToX = (col) => X_LEFT + col * COL_STEP;
    const valueToY = (row, v) => {
      const dy = Math.max(-AMP_PX, Math.min(AMP_PX, v * state.yScale));
      return STRIP_CY[row] - dy;
    };
    state.valueToY = valueToY;

    // Compute exact features (RMS, Kurtosis with 3 for normal, Crest Factor) once per record
    for (let r = 0; r < 3; r++) {
      const arr = records[r];
      const n = arr.length;
      let sum = 0;
      let sumSq = 0;
      let peak = 0;
      for (let i = 0; i < n; i++) {
        const v = arr[i];
        sum += v;
        sumSq += v * v;
        const a = Math.abs(v);
        if (a > peak) peak = a;
      }
      const mean = sum / n;
      const rms = Math.sqrt(sumSq / n);
      let m2 = 0;
      let m4 = 0;
      for (let i = 0; i < n; i++) {
        const d = arr[i] - mean;
        const d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
      }
      const variance = m2 / n;
      const kurtosis = variance > 0 ? (m4 / n) / (variance * variance) : 0;
      const crest = rms > 0 ? peak / rms : 0;

      state.features.push({
        rms: rms.toFixed(2),
        k: kurtosis.toFixed(r === 0 ? 2 : 1),
        cf: crest.toFixed(1),
      });

      // Precompute 2 px min/max column segments (never skipping samples)
      const segs = new Array(NUM_COLS);
      const lastYs = new Array(NUM_COLS);
      for (let c = 0; c < NUM_COLS; c++) {
        const iStart = Math.floor((c * n) / NUM_COLS);
        const iEnd = Math.max(iStart + 1, Math.floor(((c + 1) * n) / NUM_COLS));
        let vMin = arr[iStart];
        let vMax = arr[iStart];
        for (let i = iStart + 1; i < iEnd && i < n; i++) {
          const v = arr[i];
          if (v < vMin) vMin = v;
          if (v > vMax) vMax = v;
        }
        const x = indexToX(c);
        const yTop = valueToY(r, vMax);
        const yBot = valueToY(r, vMin);
        const yEnd = valueToY(r, arr[Math.min(iEnd - 1, n - 1)]);
        lastYs[c] = yEnd;
        if (c === 0) {
          segs[c] = `M${x} ${yTop.toFixed(1)}L${x} ${yBot.toFixed(1)}`;
        } else {
          segs[c] = `L${x} ${yTop.toFixed(1)}L${x} ${yBot.toFixed(1)}`;
        }
      }
      state.dom.traces[r].setAttribute('d', segs.join(''));
      state.colLastY[r] = lastYs;
    }

    state.hasData = true;
    this._s = state;
  },

  step(n, api) {
    if (!this._s) return;
    this._s.step = n;
    this._s.stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
  },

  draw(api, t) {
    const s = this._s;
    if (!s) return;
    const dom = s.dom;

    const easeInOut = (u) => {
      const c = Math.max(0, Math.min(1, u));
      return c < 0.5 ? 2 * c * c : 1 - Math.pow(-2 * c + 2, 2) / 2;
    };
    const easeOut = (u) => {
      const c = Math.max(0, Math.min(1, u));
      return 1 - Math.pow(1 - c, 3);
    };

    // 1. Continuous shared clock, toothed drum, common shaft & feed rollers
    const rotorDeg = ((t / s.FILL_DUR) * 360) % 360;
    const drumDeg = (rotorDeg * 0.5) % 360;
    if (dom.clockRotor) {
      dom.clockRotor.setAttribute('transform', `translate(166 518) rotate(${rotorDeg.toFixed(2)})`);
    }
    if (dom.drumTeeth) {
      dom.drumTeeth.setAttribute('transform', `translate(166 518) rotate(${drumDeg.toFixed(2)})`);
    }
    if (dom.shaftStripes) {
      const shiftY = (t * 36) % 20;
      dom.shaftStripes.setAttribute('transform', `translate(0 ${shiftY.toFixed(2)})`);
    }
    const rollerOffset = Math.sin(t * 4.5) * 9;
    for (let r = 0; r < 3; r++) {
      const line = dom.rollerLines[r];
      if (line) {
        const yStr = rollerOffset.toFixed(2);
        line.setAttribute('y1', yStr);
        line.setAttribute('y2', yStr);
      }
    }

    if (!s.hasData) return;

    // 2. Synchronized cycle phase for all three strips
    const tCycle = ((t % s.CYCLE) + s.CYCLE) % s.CYCLE;
    const isFilling = tCycle < s.FILL_DUR;
    const isTransfer = tCycle >= s.FILL_DUR && tCycle < s.FILL_DUR + s.TRANSFER_DUR;
    const isReturn = tCycle >= s.RETURN_START;

    let colCount = s.NUM_COLS;
    let penDx = s.PLOT_W;
    let traceOpacity = 1;

    if (isFilling) {
      const p = tCycle / s.FILL_DUR;
      colCount = Math.max(1, Math.min(s.NUM_COLS, Math.ceil(p * s.NUM_COLS)));
      penDx = p * s.PLOT_W;
      traceOpacity = 1;
    } else if (isReturn) {
      const rp = (tCycle - s.RETURN_START) / s.RETURN_DUR;
      penDx = s.PLOT_W * (1 - easeInOut(rp));
      traceOpacity = Math.max(0, 1 - rp / 0.65);
      colCount = s.NUM_COLS;
    }

    // Reveal the precomputed paths only as far as the shared pen.
    const width = (isFilling ? penDx : s.PLOT_W).toFixed(2);
    if (width !== s.lastWidth) {
      for (const reveal of dom.reveals) reveal.setAttribute('width', width);
      s.lastWidth = width;
    }
    const opStr = traceOpacity.toFixed(3);
    for (let r = 0; r < 3; r++) {
      if (dom.traces[r]) dom.traces[r].setAttribute('opacity', opStr);
    }

    // Update ganged pen carriage & individual pen tips
    if (dom.penCarriage) {
      dom.penCarriage.setAttribute('transform', `translate(${penDx.toFixed(2)} 0)`);
    }
    const activeColIdx = Math.max(0, Math.min(s.NUM_COLS - 1, colCount - 1));
    for (let r = 0; r < 3; r++) {
      const pen = dom.pens[r];
      if (!pen) continue;
      let py = s.STRIP_CY[r];
      if (isFilling) {
        py = s.colLastY[r][activeColIdx];
      } else if (!isReturn) {
        py = s.colLastY[r][s.NUM_COLS - 1];
      } else {
        const rp = (tCycle - s.RETURN_START) / s.RETURN_DUR;
        const endY = s.colLastY[r][s.NUM_COLS - 1];
        py = endY + (s.STRIP_CY[r] - endY) * easeInOut(rp);
      }
      pen.setAttribute('transform', `translate(440 ${py.toFixed(2)})`);
    }

    // 3. Transfer pulses from right gate into summary slots
    for (let r = 0; r < 3; r++) {
      const pulse = dom.transfers[r];
      if (!pulse) continue;
      if (isTransfer) {
        const tp = (tCycle - s.FILL_DUR) / s.TRANSFER_DUR;
        const px = 1322 + easeOut(tp) * 42;
        const pop = tp < 0.8 ? 1 : (1 - tp) / 0.2;
        pulse.setAttribute('cx', px.toFixed(1));
        pulse.setAttribute('opacity', Math.max(0, pop).toFixed(3));
      } else {
        pulse.setAttribute('opacity', '0');
      }
    }

    // 4. Latch calculated summaries after transfer completes; reset cleanly on return
    const shouldShowSummaries = tCycle >= s.FILL_DUR + s.TRANSFER_DUR * 0.75 && !isReturn;
    if (shouldShowSummaries !== s.summariesShown) {
      s.summariesShown = shouldShowSummaries;
      for (let r = 0; r < 3; r++) {
        const feat = s.features[r];
        const vals = dom.vals[r];
        const slots = dom.slots[r];
        const keys = ['rms', 'k', 'cf'];
        for (let k = 0; k < keys.length; k++) {
          const key = keys[k];
          if (vals[key]) {
            vals[key].textContent = shouldShowSummaries ? feat[key] : '–';
          }
          if (slots[key]) {
            slots[key].setAttribute(
              'stroke',
              shouldShowSummaries ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)'
            );
          }
        }
      }
    }

    // 5. Step-specific visual choreography (Step 1: Same window, Step 2: Division tokens -> bounds, Step 3: Matched start/stop)
    const step = s.step;
    const elapsedStep = Math.max(0, t - Math.max(s.stepStarted, s.FILL_DUR));

    let winLabelOp = 1;
    let divOp = 0;
    let countTokenOp = 0;
    let rateTokenOp = 0;
    let countX = 880;
    let countY = 518;
    let rateX = 166;
    let rateY = 430;
    let leftGateAccent = false;
    let rightGateAccent = false;

    if (step === 2) {
      // 0..1.15 s: count & rate tokens fly from strips & clock into the dimension arrow
      // 1.25..1.55 s: division equation blooms onto the dimension arrow
      // 1.4 s+: common time bounds (0 s and 1 s) highlight
      if (elapsedStep > 0 && elapsedStep < 1.25) {
        const u = easeInOut(elapsedStep / 1.15);
        countX = 880 - 150 * u;
        countY = 518 - 127 * easeInOut((u - 0.85) / 0.15);
        rateX = 166 + (1010 - 166) * u;
        rateY = 460 - 84 * u + Math.sin(u * Math.PI) * 36;

        const fadeIn = Math.min(1, elapsedStep / 0.25);
        const fadeOut = elapsedStep > 0.95 ? Math.max(0, 1 - (elapsedStep - 0.95) / 0.3) : 1;
        countTokenOp = fadeIn * fadeOut;
        rateTokenOp = fadeIn * fadeOut;
      }
      divOp = easeOut((elapsedStep - 1.25) / 0.3);
      winLabelOp = elapsedStep > 0 ? 0 : 1;

      if (elapsedStep >= 1.35) {
        leftGateAccent = true;
        rightGateAccent = true;
      }
    } else if (step >= 3) {
      // Matched start/stop emphasis while keeping the duration readout visible
      winLabelOp = 0;
      divOp = 1;
      // Highlight left gate as all three traces start together, right gate as they stop together
      if (tCycle < 0.9) {
        leftGateAccent = true;
      } else if (tCycle >= s.FILL_DUR && tCycle < s.FILL_DUR + 1.1) {
        rightGateAccent = true;
      }
    }

    if (dom.windowLabelGroup) dom.windowLabelGroup.setAttribute('opacity', winLabelOp.toFixed(3));
    if (dom.divisionGroup) dom.divisionGroup.setAttribute('opacity', divOp.toFixed(3));

    if (dom.tokenCount) {
      dom.tokenCount.setAttribute('opacity', countTokenOp.toFixed(3));
      if (countTokenOp > 0) {
        dom.tokenCount.setAttribute('transform', `translate(${countX.toFixed(1)} ${countY.toFixed(1)})`);
      }
    }
    if (dom.tokenRate) {
      dom.tokenRate.setAttribute('opacity', rateTokenOp.toFixed(3));
      if (rateTokenOp > 0) {
        dom.tokenRate.setAttribute('transform', `translate(${rateX.toFixed(1)} ${rateY.toFixed(1)})`);
      }
    }

    const leftColor = leftGateAccent ? 'var(--sk-accent)' : 'var(--sk-navy)';
    const rightColor = rightGateAccent ? 'var(--sk-accent)' : 'var(--sk-navy)';
    if (dom.gateLeftLine) dom.gateLeftLine.setAttribute('stroke', leftColor);
    if (dom.gateRightLine) dom.gateRightLine.setAttribute('stroke', rightColor);
    if (dom.tick0) dom.tick0.setAttribute('fill', leftColor);
    if (dom.tick2) dom.tick2.setAttribute('fill', rightColor);
  },

  dispose() {
    this._s = null;
  },
});

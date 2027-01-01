Scene.register('muscle-limits', {
  setup(api) {
    const SVG_NS = 'http://www.w3.org/2000/svg';
    const root = api && api.slide ? api.slide : document;
    const q = (id) => root.querySelector(`#muscle-limits-${id}`);

    // Geometry constants matching scene.svg.js exactly
    const SCR_X = 878;
    const SCR_W = 628;
    const Y_ZERO = 402;
    const Y_MAX_AMP = 94;       // ±peak sits at y 308..496 inside 288..516
    const COL_W = 2;
    const N_COLS = Math.floor(SCR_W / COL_W); // 314 columns of 2 px
    const WIN_SAMPLES = 1000;   // 1000 samples of Signals.early (~5 bursts)
    const NOTCHES_Y = [358, 336, 380, 314]; // drawn gauge ticks (step = 22 px)
    const MIN_BURST_GAP = 60;   // samples (~38 px) to keep 1 tally click per burst

    // Kinematics matching SVG rest pose: translate(215 572) rotate(-6)
    const PIVOT_X = 215;
    const PIVOT_Y = 572;
    const PIN_LX = 118;         // electrode bottom hole in forearm local coords
    const PIN_LY = 12;
    const PLUG_LX = 144;        // electrode cable plug tip in forearm local coords
    const PLUG_LY = -14;
    const CH_STRING_LEN = 146;  // matches resting pin (334,572) -> tag (334,718)
    const PAWL_PX = 1682;
    const PAWL_PY = 326;

    // Cycle timing: 5.6 s sweep + 2.8 s hold (>= 2.5 s) = 8.4 s (inside 6-10 s)
    const SWEEP_DUR = 5.6;
    const HOLD_DUR = 2.8;
    const FADE_DUR = 0.45;
    const CYCLE_DUR = SWEEP_DUR + HOLD_DUR;
    const PULSE_SPEED = 1200;   // px/s along threshold line to actuator
    const CLICK_DUR = 0.36;     // mechanical actuator + pawl + ratchet cycle
    const ARM_PERIOD = 4.2;     // independent steady flexion rhythm
    const ARM_PHASE0 = Math.acos(0.7); // starts cleanly at -6.0 deg at t=0

    // Cache all DOM elements
    const els = {
      forearm: q('forearm-group'),
      bellyFlex: q('belly-flex'),
      cableOuter: q('cable-outer'),
      cableInner: q('cable-inner'),
      statusLed: q('status-led'),
      windowSweep: q('window-sweep'),
      thresholdLine: q('threshold-line'),
      tracePath: q('trace-path'),
      traceOver: q('trace-over'),
      traceReveal: q('trace-reveal'),
      crossingDots: q('crossing-dots'),
      cursor: q('cursor'),
      cursorDot: q('cursor-dot'),
      durationFill: q('duration-fill'),
      thresholdLink: q('threshold-link'),
      thresholdHandle: q('threshold-handle'),
      wheelRotor: q('wheel-rotor'),
      actuator: q('actuator'),
      pawl: q('pawl'),
      stepPulses: q('step-pulses'),
      channelString: q('channel-string'),
      tagChannel: q('tag-channel'),
      tagChannelSway: q('tag-channel-sway'),
      tagTraceSway: q('tag-trace-sway'),
      tagDurationSway: q('tag-duration-sway'),
      tagThresholdSway: q('tag-threshold-sway'),
    };

    // Data preparation: exclusively from global Signals.early (no invented fallback)
    const raw = (typeof Signals !== 'undefined' && Signals && Signals.early && Signals.early.length > 0)
      ? Signals.early
      : null;

    const samples = [];
    let nSamples = 0;
    let yScale = 1;
    let threshY = 358;
    let threshVal = 0;
    const baseCols = [];
    const overChunks = [];
    const sampleColumns = [];
    const crossings = [];
    const dotNodes = [];
    const pulseNodes = [];
    const beadNodes = [];

    const xOf = (idx) => SCR_X + (nSamples > 1 ? (idx / (nSamples - 1)) * SCR_W : 0);
    const yOf = (val) => Y_ZERO - val * yScale;
    const valOfY = (y) => (Y_ZERO - y) / yScale;

    function detectCrossings(tVal) {
      const found = [];
      let lastIdx = -MIN_BURST_GAP;
      for (let i = 1; i < nSamples; i++) {
        const prev = samples[i - 1];
        const curr = samples[i];
        if (prev <= tVal && curr > tVal && (i - lastIdx) >= MIN_BURST_GAP) {
          const dv = curr - prev;
          const frac = dv > 0 ? (tVal - prev) / dv : 0;
          const exactIdx = (i - 1) + frac;
          const cx = xOf(exactIdx);
          if (cx < SCR_X || cx >= SCR_X + SCR_W) continue;
          const u = nSamples > 1 ? exactIdx / (nSamples - 1) : 0;
          const d1 = Math.max(0, 1612 - cx);
          const d2 = Math.hypot(24, 358 - threshY);
          const pulseTotal = d1 + d2;
          const pulseDur = Math.max(0.20, Math.min(0.62, pulseTotal / PULSE_SPEED));
          const tHit = u * SWEEP_DUR;
          found.push({
            idx: exactIdx,
            sample: i,
            x: cx,
            u,
            tHit,
            d1,
            d2,
            pulseTotal,
            pulseDur,
            tClick: tHit + pulseDur,
          });
          lastIdx = i;
        }
      }
      return found;
    }

    function applyThresholdY(y) {
      const ys = y.toFixed(1);
      if (els.thresholdLine) {
        els.thresholdLine.setAttribute('y1', ys);
        els.thresholdLine.setAttribute('y2', ys);
      }
      if (els.thresholdLink) {
        els.thresholdLink.setAttribute('y1', ys);
        els.thresholdLink.setAttribute('y2', ys);
      }
      if (els.thresholdHandle) {
        els.thresholdHandle.setAttribute('transform', `translate(0 ${ys})`);
      }
    }

    // Clear dynamic groups safely on re-setup
    if (els.crossingDots) {
      while (els.crossingDots.firstChild) els.crossingDots.removeChild(els.crossingDots.firstChild);
    }
    if (els.stepPulses) {
      while (els.stepPulses.firstChild) els.stepPulses.removeChild(els.stepPulses.firstChild);
    }

    if (raw) {
      nSamples = Math.min(WIN_SAMPLES, raw.length);
      let maxAbs = 0;
      for (let i = 0; i < nSamples; i++) {
        const v = Number(raw[i]);
        const safeV = Number.isFinite(v) ? v : 0;
        samples.push(safeV);
        const av = Math.abs(safeV);
        if (av > maxAbs) maxAbs = av;
      }
      yScale = maxAbs > 0 ? Y_MAX_AMP / maxAbs : 1;

      // Prefer y=358 (matches drawn gauge handle & dashed line); adjust to nearest drawn notch only if sparse/crowded
      threshY = 358;
      threshVal = valOfY(threshY);
      let chosen = detectCrossings(threshVal);
      if (chosen.length < 2 || chosen.length > 10) {
        for (let k = 0; k < NOTCHES_Y.length; k++) {
          const ny = NOTCHES_Y[k];
          threshY = ny;
          const nv = valOfY(ny);
          const cand = detectCrossings(nv);
          if (cand.length >= 2 && cand.length <= 10) {
            threshVal = nv;
            chosen = cand;
            break;
          }
        }
        if (chosen.length < 2 || chosen.length > 10) {
          threshY = 358;
          threshVal = valOfY(358);
          chosen = detectCrossings(threshVal);
        }
      }
      applyThresholdY(threshY);
      for (let i = 0; i < chosen.length; i++) crossings.push(chosen[i]);

      // Build exact 2 px min/max column trace (zero skipped samples)
      let fullD = '';
      for (let c = 0; c < N_COLS; c++) {
        const i0 = Math.floor((c / N_COLS) * nSamples);
        let i1 = Math.floor(((c + 1) / N_COLS) * nSamples);
        if (i1 <= i0) i1 = Math.min(nSamples, i0 + 1);
        for (let i = i0; i < i1; i++) sampleColumns[i] = c;
        const firstV = samples[i0];
        const lastV = samples[i1 - 1];
        let minV = firstV;
        let maxV = firstV;
        for (let i = i0 + 1; i < i1; i++) {
          const v = samples[i];
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
        const px = SCR_X + c * COL_W + COL_W * 0.5;
        const yFirst = yOf(firstV);
        const yMin = yOf(minV);
        const yMax = yOf(maxV);
        const yLast = yOf(lastV);
        baseCols.push({ px, yFirst, yMin, yMax, yLast, minV, maxV });
        fullD += (c === 0 ? 'M' : ' L')
          + `${px.toFixed(1)} ${yFirst.toFixed(1)}`
          + ` L${px.toFixed(1)} ${yMin.toFixed(1)}`
          + ` L${px.toFixed(1)} ${yMax.toFixed(1)}`
          + ` L${px.toFixed(1)} ${yLast.toFixed(1)}`;
      }
      if (els.tracePath) els.tracePath.setAttribute('d', fullD);

      // Build exact orange above-threshold overlay chunks aligned column-for-column
      let prevAboveEnd = false;
      for (let c = 0; c < N_COLS; c++) {
        const col = baseCols[c];
        const nextFirstAbove = (c + 1 < N_COLS) ? (baseCols[c + 1].yFirst < threshY) : false;
        if (col.maxV > threshVal) {
          const yF = Math.min(col.yFirst, threshY);
          const yB = Math.min(col.yMin, threshY);
          const yT = col.yMax;
          const yL = Math.min(col.yLast, threshY);
          let seg = '';
          if (!prevAboveEnd) {
            if (col.yFirst < threshY) {
              seg += `M${(col.px - 1).toFixed(1)} ${threshY.toFixed(1)} L${col.px.toFixed(1)} ${yF.toFixed(1)}`;
            } else {
              seg += `M${col.px.toFixed(1)} ${yF.toFixed(1)}`;
            }
          } else {
            seg += ` L${col.px.toFixed(1)} ${yF.toFixed(1)}`;
          }
          seg += ` L${col.px.toFixed(1)} ${yB.toFixed(1)} L${col.px.toFixed(1)} ${yT.toFixed(1)} L${col.px.toFixed(1)} ${yL.toFixed(1)}`;
          if (col.yLast < threshY && !nextFirstAbove) {
            seg += ` L${(col.px + 1).toFixed(1)} ${threshY.toFixed(1)}`;
          }
          overChunks.push({ c, d: seg });
          prevAboveEnd = (col.yLast < threshY);
        } else {
          prevAboveEnd = false;
        }
      }

      if (els.traceOver) els.traceOver.setAttribute('d', overChunks.map(chunk => chunk.d).join(''));

      // Match the marker to the displayed min/max polyline at the crossing's column.
      for (const crossing of crossings) {
        const index = sampleColumns[crossing.sample];
        const col = baseCols[index];
        const prev = baseCols[index - 1];
        crossing.x = col.px;
        if (prev && prev.yLast >= threshY && col.yFirst < threshY) {
          const fraction = (prev.yLast - threshY) / (prev.yLast - col.yFirst);
          crossing.x = prev.px + fraction * (col.px - prev.px);
        }
        crossing.d1 = 1612 - crossing.x;
        crossing.pulseTotal = crossing.d1 + crossing.d2;
        crossing.pulseDur = Math.max(0.20, Math.min(0.62, crossing.pulseTotal / PULSE_SPEED));
        crossing.tHit = ((crossing.x - SCR_X) / SCR_W) * SWEEP_DUR;
        crossing.tClick = crossing.tHit + crossing.pulseDur;
      }

      // Create crossing dot pairs (saved ghost ring + active solid orange dot)
      if (els.crossingDots) {
        for (let i = 0; i < crossings.length; i++) {
          const cr = crossings[i];
          const ghost = document.createElementNS(SVG_NS, 'circle');
          ghost.setAttribute('cx', cr.x.toFixed(1));
          ghost.setAttribute('cy', threshY.toFixed(1));
          ghost.setAttribute('r', '8.5');
          ghost.setAttribute('fill', 'var(--sk-card)');
          ghost.setAttribute('stroke', 'var(--sk-accent)');
          ghost.setAttribute('stroke-width', '2.5');
          ghost.setAttribute('opacity', '0');
          els.crossingDots.appendChild(ghost);

          const active = document.createElementNS(SVG_NS, 'circle');
          active.setAttribute('cx', cr.x.toFixed(1));
          active.setAttribute('cy', threshY.toFixed(1));
          active.setAttribute('r', '7');
          active.setAttribute('fill', 'var(--sk-accent)');
          active.setAttribute('stroke', 'var(--sk-navy)');
          active.setAttribute('stroke-width', '2.5');
          active.setAttribute('opacity', '0');
          els.crossingDots.appendChild(active);

          dotNodes.push({ ghost, active, lastOpacity: -1 });
        }
      }
    }

    // Create traveling pulse circles (cable signal beads + threshold crossing pulses)
    if (els.stepPulses) {
      for (let i = 0; i < 2; i++) {
        const bead = document.createElementNS(SVG_NS, 'circle');
        bead.setAttribute('r', '5.5');
        bead.setAttribute('fill', 'var(--sk-blue-mid)');
        bead.setAttribute('stroke', 'var(--sk-card)');
        bead.setAttribute('stroke-width', '2');
        bead.setAttribute('opacity', '0');
        els.stepPulses.appendChild(bead);
        beadNodes.push(bead);
      }

      for (let i = 0; i < crossings.length; i++) {
        const p = document.createElementNS(SVG_NS, 'circle');
        p.setAttribute('r', '8');
        p.setAttribute('fill', 'var(--sk-accent)');
        p.setAttribute('stroke', 'var(--sk-navy)');
        p.setAttribute('stroke-width', '2.5');
        p.setAttribute('opacity', '0');
        els.stepPulses.appendChild(p);
        pulseNodes.push(p);
      }
    }

    // Helper math
    const clamp01 = (v) => (v < 0 ? 0 : (v > 1 ? 1 : v));
    const easeOutCubic = (v) => {
      const m = 1 - clamp01(v);
      return 1 - m * m * m;
    };
    const easeInOut = (v) => {
      const c = clamp01(v);
      return c * c * (3 - 2 * c);
    };
    const clickDetent = (v) => {
      if (v <= 0) return 0;
      if (v >= 1) return 1;
      return 1 - Math.exp(-4.6 * v) * Math.cos(1.8 * Math.PI * v);
    };
    const bezierPt = (p0, p1, p2, p3, u) => {
      const m = 1 - u;
      const m2 = m * m;
      const u2 = u * u;
      return [
        m2 * m * p0[0] + 3 * m2 * u * p1[0] + 3 * m * u2 * p2[0] + u2 * u * p3[0],
        m2 * m * p0[1] + 3 * m2 * u * p1[1] + 3 * m * u2 * p2[1] + u2 * u * p3[1],
      ];
    };

    const state = {
      els,
      samples,
      baseCols,
      crossings,
      dotNodes,
      pulseNodes,
      beadNodes,
      nSamples,
      yScale,
      threshY,
      threshVal,
      currentStep: 0,
      wheelBaseDeg: 0,
      lastWheelDeg: 0,
      lastTraceStep: -1,
      SCR_X,
      SCR_W,
      Y_ZERO,
      PIVOT_X,
      PIVOT_Y,
      PIN_LX,
      PIN_LY,
      PLUG_LX,
      PLUG_LY,
      CH_STRING_LEN,
      PAWL_PX,
      PAWL_PY,
      SWEEP_DUR,
      HOLD_DUR,
      FADE_DUR,
      CYCLE_DUR,
      CLICK_DUR,
      ARM_PERIOD,
      ARM_PHASE0,
      yOf,
      clamp01,
      easeOutCubic,
      easeInOut,
      clickDetent,
      bezierPt,
    };

    this._s = state;
    this._applyStepStyle(1);
    state.currentStep = 1;
    this._render(api || { stepStarted: 0 }, 0);
  },

  _applyStepStyle(stepNum) {
    const s = this._s;
    if (!s) return;
    const isSaved = stepNum >= 2;
    if (s.els.thresholdLine) {
      s.els.thresholdLine.setAttribute('stroke-dasharray', isSaved ? '14 6' : '12 9');
      s.els.thresholdLine.setAttribute('stroke-width', isSaved ? '4' : '3.5');
    }
    if (s.els.thresholdLink) {
      s.els.thresholdLink.setAttribute('stroke-dasharray', isSaved ? 'none' : '6 5');
      s.els.thresholdLink.setAttribute('stroke-width', isSaved ? '3.5' : '2.5');
    }
    for (let i = 0; i < s.dotNodes.length; i++) {
      s.dotNodes[i].ghost.setAttribute('opacity', isSaved ? '0.45' : '0');
    }
    s.lastTraceStep = stepNum;
  },

  step(n, api) {
    const s = this._s;
    if (!s) return;
    const nextStep = Math.max(1, Number(n) || 1);

    // Keep wheel turning forward seamlessly on 1 -> 2; reset on backward jump to 1
    if (s.currentStep === 1 && nextStep >= 2) {
      s.wheelBaseDeg = s.lastWheelDeg;
    } else if (nextStep < s.currentStep) {
      s.wheelBaseDeg = 0;
    } else if (s.currentStep === 0) {
      s.wheelBaseDeg = 0;
    }

    s.currentStep = nextStep;
    this._applyStepStyle(nextStep);

    const tNow = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    this._render(api || { stepStarted: tNow }, tNow);
  },

  draw(api, t) {
    if (!this._s) return;
    this._render(api, Number.isFinite(t) ? t : 0);
  },

  _render(api, t) {
    const s = this._s;
    const els = s.els;
    const TWO_PI = Math.PI * 2;
    const started = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    const elapsed = Math.max(0, t - started);

    // 1. Forearm independent steady flexion (never jumps across steps)
    const flex = 0.5 - 0.5 * Math.cos((TWO_PI * t) / s.ARM_PERIOD + s.ARM_PHASE0);
    const armDeg = -4.5 - 9.0 * flex; // stays inside -4.5..-13.5 deg, clear of tags and headline
    const armRad = (armDeg * Math.PI) / 180;
    const cosA = Math.cos(armRad);
    const sinA = Math.sin(armRad);

    if (els.forearm) {
      els.forearm.setAttribute('transform', `translate(${s.PIVOT_X} ${s.PIVOT_Y}) rotate(${armDeg.toFixed(2)})`);
    }
    if (els.bellyFlex) {
      els.bellyFlex.setAttribute('opacity', (0.18 + 0.62 * flex).toFixed(2));
      els.bellyFlex.setAttribute('stroke-width', (2.4 + 1.8 * flex).toFixed(2));
    }

    // 2. Electrode plug & live flexible cable following the forearm
    const sx = s.PIVOT_X + s.PLUG_LX * cosA - s.PLUG_LY * sinA;
    const sy = s.PIVOT_Y + s.PLUG_LX * sinA + s.PLUG_LY * cosA;
    const dSX = sx - 357;
    const dSY = sy - 543;
    const midX = 565 + dSX * 0.12;
    const midY = 654 + dSY * 0.35;
    const p0 = [sx, sy];
    const p1 = [385 + dSX * 0.85, 645 + dSY * 0.90];
    const p2 = [480 + dSX * 0.25, midY];
    const p3 = [midX, midY];
    const p4 = [695, midY];
    const p5 = [745, 472];
    const p6 = [812, 472];

    const cableD = `M${p0[0].toFixed(1)} ${p0[1].toFixed(1)}`
      + ` C${p1[0].toFixed(1)} ${p1[1].toFixed(1)} ${p2[0].toFixed(1)} ${p2[1].toFixed(1)} ${p3[0].toFixed(1)} ${p3[1].toFixed(1)}`
      + ` C${p4[0].toFixed(1)} ${p4[1].toFixed(1)} ${p5[0].toFixed(1)} ${p5[1].toFixed(1)} ${p6[0].toFixed(1)} ${p6[1].toFixed(1)}`;
    if (els.cableOuter) els.cableOuter.setAttribute('d', cableD);
    if (els.cableInner) els.cableInner.setAttribute('d', cableD);

    // Subtle signal beads traveling from electrode to recorder jack
    for (let i = 0; i < s.beadNodes.length; i++) {
      const bPhase = ((t / 2.2) + i * 0.5) % 1;
      const pt = bPhase < 0.46
        ? s.bezierPt(p0, p1, p2, p3, bPhase / 0.46)
        : s.bezierPt(p3, p4, p5, p6, (bPhase - 0.46) / 0.54);
      const bOp = bPhase < 0.08 ? (bPhase / 0.08) : (bPhase > 0.90 ? ((1 - bPhase) / 0.10) : 1);
      s.beadNodes[i].setAttribute('cx', pt[0].toFixed(1));
      s.beadNodes[i].setAttribute('cy', pt[1].toFixed(1));
      s.beadNodes[i].setAttribute('r', (4.8 + 1.2 * flex).toFixed(2));
      s.beadNodes[i].setAttribute('opacity', (0.85 * bOp).toFixed(2));
    }

    // 3. Sweep cycle phase & smooth loop fade (no jump on repeat)
    const completedCycles = Math.floor(elapsed / s.CYCLE_DUR);
    const sweepT = elapsed - completedCycles * s.CYCLE_DUR;
    const u = s.clamp01(sweepT / s.SWEEP_DUR);
    const fadeOut = sweepT > (s.CYCLE_DUR - s.FADE_DUR)
      ? s.clamp01((s.CYCLE_DUR - sweepT) / s.FADE_DUR)
      : 1;
    const cursorFadeIn = sweepT < 0.22 ? s.clamp01(sweepT / 0.22) : 1;
    const curX = s.SCR_X + u * s.SCR_W;
    const sweepW = Math.max(0, curX - s.SCR_X);

    if (els.windowSweep) {
      els.windowSweep.setAttribute('width', sweepW.toFixed(1));
      els.windowSweep.setAttribute('opacity', (0.65 * fadeOut).toFixed(2));
    }
    if (els.durationFill) {
      els.durationFill.setAttribute('width', sweepW.toFixed(1));
      els.durationFill.setAttribute('opacity', fadeOut.toFixed(2));
    }
    if (els.cursor) {
      els.cursor.setAttribute('transform', `translate(${curX.toFixed(1)} 0)`);
      els.cursor.setAttribute('opacity', (fadeOut * cursorFadeIn).toFixed(2));
    }

    // Cursor tracking exact interpolated signal value
    if (s.nSamples > 0 && els.cursorDot) {
      const fIdx = u * (s.nSamples - 1);
      const i0 = Math.floor(fIdx);
      const i1 = Math.min(s.nSamples - 1, i0 + 1);
      const curVal = s.samples[i0] + (s.samples[i1] - s.samples[i0]) * (fIdx - i0);
      const curY = s.yOf(curVal);
      const isOver = curVal > s.threshVal;
      els.cursorDot.setAttribute('cy', curY.toFixed(1));
      els.cursorDot.setAttribute('stroke', isOver ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      els.cursorDot.setAttribute('fill', isOver ? 'var(--sk-accent-soft)' : 'var(--sk-card)');
    }

    // Reveal the precomputed overlay with the sweep window.
    if (els.traceReveal) els.traceReveal.setAttribute('width', sweepW.toFixed(1));
    if (els.traceOver) els.traceOver.setAttribute('opacity', fadeOut.toFixed(2));

    // 5. Crossing dots, traveling step pulses, actuator, pawl & ratchet wheel
    let pushMax = 0;
    let cycleWheelDeg = 0;
    let clickLed = 0;
    let threshNudge = 0;

    for (let i = 0; i < s.crossings.length; i++) {
      const cr = s.crossings[i];
      const dtHit = sweepT - cr.tHit;
      const dn = s.dotNodes[i];

      if (dn) {
        if (dtHit >= 0) {
          const pop = dtHit < 0.32 ? Math.sin((dtHit / 0.32) * Math.PI) : 0;
          dn.active.setAttribute('r', (7 + 3.5 * pop).toFixed(2));
          dn.active.setAttribute('opacity', fadeOut.toFixed(2));
        } else {
          dn.active.setAttribute('opacity', '0');
          dn.active.setAttribute('r', '7');
        }
      }

      // Traveling orange pulse from exact crossing -> threshold link -> solenoid actuator
      const pNode = s.pulseNodes[i];
      if (pNode) {
        if (dtHit >= 0 && dtHit <= cr.pulseDur) {
          const pu = dtHit / cr.pulseDur;
          const pEase = 0.72 * pu + 0.28 * pu * pu;
          const dist = pEase * cr.pulseTotal;
          let px;
          let py;
          if (dist <= cr.d1 || cr.d2 <= 0) {
            px = cr.x + dist;
            py = s.threshY;
          } else {
            const f2 = (dist - cr.d1) / cr.d2;
            px = 1612 + 24 * f2;
            py = s.threshY + (358 - s.threshY) * f2;
          }
          const pOp = pu < 0.08 ? (pu / 0.08) : (pu > 0.86 ? ((1 - pu) / 0.14) : 1);
          const pR = pu > 0.86 ? (5 - 2 * ((pu - 0.86) / 0.14)) : 5;
          pNode.setAttribute('cx', px.toFixed(1));
          pNode.setAttribute('cy', py.toFixed(1));
          pNode.setAttribute('r', pR.toFixed(2));
          pNode.setAttribute('opacity', pOp.toFixed(2));
        } else {
          pNode.setAttribute('opacity', '0');
        }
      }

      // Solenoid click when pulse arrives
      const dtClick = sweepT - cr.tClick;
      if (dtClick >= 0) {
        const cU = dtClick / s.CLICK_DUR;
        cycleWheelDeg += 30 * s.clickDetent(cU);

        if (dtClick <= s.CLICK_DUR) {
          let push = 0;
          if (dtClick < 0.11) {
            push = s.easeOutCubic(dtClick / 0.11);
          } else if (dtClick < 0.17) {
            push = 1;
          } else {
            push = 1 - s.easeInOut((dtClick - 0.17) / (s.CLICK_DUR - 0.17));
          }
          if (push > pushMax) pushMax = push;
        }

        if (dtClick < 0.24) {
          const fl = Math.sin((dtClick / 0.24) * Math.PI);
          if (fl > clickLed) clickLed = fl;
        }

        if (dtClick < 0.85) {
          threshNudge += 1.0 * Math.exp(-5.2 * dtClick) * Math.sin(18 * dtClick);
        }
      }
    }

    // Actuator plunger, pawl rotation (keeps lower pin seated on plunger), and continuous ratchet rotation
    const actDx = 9.0 * pushMax;
    const pawlDeg = -(Math.asin(Math.min(0.85, actDx / 32)) * 180) / Math.PI;
    const totalWheelDeg = s.wheelBaseDeg + completedCycles * s.crossings.length * 30 + cycleWheelDeg;
    s.lastWheelDeg = totalWheelDeg;

    if (els.actuator) {
      els.actuator.setAttribute('transform', `translate(${actDx.toFixed(2)} 0)`);
    }
    if (els.pawl) {
      els.pawl.setAttribute('transform', `translate(${s.PAWL_PX} ${s.PAWL_PY}) rotate(${pawlDeg.toFixed(2)})`);
    }
    if (els.wheelRotor) {
      els.wheelRotor.setAttribute('transform', `rotate(${(totalWheelDeg % 360).toFixed(2)})`);
    }

    // Status LED breathing blue, blinking orange in sync with each tally click
    if (els.statusLed) {
      if (clickLed > 0.15) {
        els.statusLed.setAttribute('fill', 'var(--sk-accent)');
        els.statusLed.setAttribute('opacity', (0.75 + 0.25 * clickLed).toFixed(2));
      } else {
        els.statusLed.setAttribute('fill', 'var(--sk-blue-mid)');
        els.statusLed.setAttribute('opacity', (0.58 + 0.42 * (0.5 + 0.5 * Math.sin(t * 2.6))).toFixed(2));
      }
    }

    // 6. Hanging tags: independent gentle pendulum rhythms tied to their anchor pins
    const pinX = s.PIVOT_X + s.PIN_LX * cosA - s.PIN_LY * sinA;
    const pinY = s.PIVOT_Y + s.PIN_LX * sinA + s.PIN_LY * cosA;
    const chAngDeg = 2.0 * Math.sin((TWO_PI * t) / 3.9 + 0.4) + 0.9 * (flex - 0.5);
    const chRad = (chAngDeg * Math.PI) / 180;
    const chX2 = pinX + s.CH_STRING_LEN * Math.sin(chRad);
    const chY2 = pinY + s.CH_STRING_LEN * Math.cos(chRad);

    if (els.channelString) {
      els.channelString.setAttribute('x1', pinX.toFixed(1));
      els.channelString.setAttribute('y1', pinY.toFixed(1));
      els.channelString.setAttribute('x2', chX2.toFixed(1));
      els.channelString.setAttribute('y2', chY2.toFixed(1));
    }
    if (els.tagChannel) {
      els.tagChannel.setAttribute('transform', `translate(${chX2.toFixed(1)} ${chY2.toFixed(1)})`);
    }
    if (els.tagChannelSway) {
      els.tagChannelSway.setAttribute('transform', `rotate(${(-chAngDeg * 0.75).toFixed(2)})`);
    }

    const durEnd = sweepT - s.SWEEP_DUR;
    const durNudge = (durEnd >= 0 && durEnd < 0.8)
      ? 0.85 * Math.exp(-5.0 * durEnd) * Math.sin(15 * durEnd)
      : 0;

    if (els.tagTraceSway) {
      const trAng = 1.5 * Math.sin((TWO_PI * t) / 4.7 + 1.3);
      els.tagTraceSway.setAttribute('transform', `rotate(${trAng.toFixed(2)})`);
    }
    if (els.tagDurationSway) {
      const duAng = 1.4 * Math.sin((TWO_PI * t) / 5.2 + 2.5) + durNudge;
      els.tagDurationSway.setAttribute('transform', `rotate(${duAng.toFixed(2)})`);
    }
    if (els.tagThresholdSway) {
      const thAng = 1.3 * Math.sin((TWO_PI * t) / 4.3 + 0.9) + threshNudge;
      els.tagThresholdSway.setAttribute('transform', `rotate(${thAng.toFixed(2)})`);
    }
  },

  dispose() {
    this._s = null;
  },
});

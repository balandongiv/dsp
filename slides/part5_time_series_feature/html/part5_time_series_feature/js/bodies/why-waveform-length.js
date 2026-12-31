Scene.register('why-waveform-length', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#why-waveform-length-' + id);

    this.els = {
      chest: q('sleeper-chest'),
      belt: q('chest-belt'),
      head: q('sleeper-head'),
      frontArm: q('front-arm'),
      cloud: q('cloud'),
      cableOuter: q('cable-outer'),
      cableInner: q('cable-inner'),
      cablePulse: q('cable-pulse'),
      tracePath: q('trace-path'),
      cursor: q('cursor'),
      penTip: q('pen-tip'),
      rollerLeft: q('roller-left'),
      rollerRight: q('roller-right'),
      threadGroup: q('thread-group'),
      windowBracket: q('window-bracket'),
      threadCurve: q('thread-curve'),
      threadExit: q('thread-exit'),
      threadStraight: q('thread-straight'),
      threadBob: q('thread-bob'),
      statusLed: q('status-led')
    };

    this.currentStep = 1;
    this.step3Start = 0;

    // Paper geometry constants
    this.paperX0 = 1364;
    this.paperX1 = 1720;
    this.paperW = this.paperX1 - this.paperX0; // 356 px
    this.baselineY = 620;

    // Breathing & sweep timing constants
    this.breathPeriod = 4.2;  // gentle, even breathing (~14 breaths/min)
    this.sweepPeriod = 12.6;  // 3 breaths per full recorder sweep

    // Deterministic high-frequency EMG-like carrier table for smooth, jump-free sampling
    this.sampleCount = 144;
    this.carrier = new Float32Array(this.sampleCount + 1);
    for (let i = 0; i <= this.sampleCount; i++) {
      const u = i / this.sampleCount;
      // Rich sum of incommensurate harmonics to look like real surface muscle activity
      const v =
        0.52 * Math.sin(u * 290.0 + 0.4) +
        0.34 * Math.sin(u * 517.0 + 1.9) +
        0.22 * Math.sin(u * 823.0 + 3.1) -
        0.18 * Math.cos(u * 1193.0 + 0.7);
      this.carrier[i] = v;
    }

    this.step(1, api);
  },

  step(n, api) {
    const prev = this.currentStep;
    this.currentStep = Math.max(1, Math.min(3, n || 1));
    if (this.currentStep === 3 && prev < 3) {
      this.step3Start = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    }
  },

  // Smooth breathing effort curve in [0, 1]: 0 = relaxed exhale, 1 = peak inhale
  breathEffort(t) {
    const phase = (t / this.breathPeriod) * Math.PI * 2;
    // Slightly fuller inhale-exhale shape, smooth everywhere
    const raw = 0.5 - 0.5 * Math.cos(phase);
    return Math.pow(raw, 1.15);
  },

  // Compute y-offset of the unscaled muscle trace at sweep fraction s in [0, 1]
  // given sweep index sweepIdx so each sweep stays continuous with breathing
  traceOffsetAt(s, sweepIdx) {
    const sampleTime = (sweepIdx + s) * this.sweepPeriod;
    const effort = this.breathEffort(sampleTime);
    // Quiet baseline + larger muscle bursts during each breath in
    const amp = 4.2 + 23.5 * effort;
    const idxF = s * this.sampleCount;
    const idx0 = Math.floor(idxF);
    const idx1 = Math.min(this.sampleCount, idx0 + 1);
    const frac = idxF - idx0;
    const c = this.carrier[idx0] * (1 - frac) + this.carrier[idx1] * frac;
    return c * amp;
  },

  // Evaluate cubic Bezier point at u in [0, 1]
  cubicPoint(p0, p1, p2, p3, u) {
    const m = 1 - u;
    const m2 = m * m;
    const u2 = u * u;
    return {
      x: m2 * m * p0.x + 3 * m2 * u * p1.x + 3 * m * u2 * p2.x + u2 * u * p3.x,
      y: m2 * m * p0.y + 3 * m2 * u * p1.y + 3 * m * u2 * p2.y + u2 * u * p3.y
    };
  },

  draw(api, t, dt) {
    const els = this.els;
    if (!els || !els.chest) return;

    const step = this.currentStep;
    const effort = this.breathEffort(t);

    // 1. MAIN MOTION: Sleeper's chest rises & falls evenly; belt stretches; head & arm settle gently
    const chestLift = -14.5 * effort;
    const chestScaleY = 1 + 0.048 * effort;
    const chestPivotX = 550;
    const chestPivotY = 674;
    els.chest.setAttribute(
      'transform',
      'translate(' + chestPivotX + ' ' + chestPivotY + ') ' +
      'scale(1 ' + chestScaleY.toFixed(4) + ') ' +
      'translate(' + (-chestPivotX) + ' ' + (-chestPivotY + chestLift * 0.25).toFixed(2) + ')'
    );

    // Belt stretches horizontally & vertically slightly around the chest
    const beltStretchX = 1 + 0.045 * effort;
    els.belt.setAttribute(
      'transform',
      'translate(546 592) scale(' + beltStretchX.toFixed(4) + ' 1) translate(-546 -592)'
    );

    // Subtle secondary settle of head & resting arm
    const headTilt = -0.8 * effort;
    const headY = -1.8 * effort;
    els.head.setAttribute(
      'transform',
      'translate(275 590) rotate(' + headTilt.toFixed(2) + ') translate(-275 ' + (-590 + headY).toFixed(2) + ')'
    );
    els.frontArm.setAttribute(
      'transform',
      'translate(0 ' + (-3.2 * effort).toFixed(2) + ')'
    );

    // Electrode cable start follows lower ribs gently
    const ribDy = chestLift * 0.42;
    const cabStartY = 656 + ribDy;
    const cabSagY = 706 + ribDy * 0.35 + Math.sin(t * 1.4) * 1.5;
    const cableD =
      'M730 ' + cabStartY.toFixed(1) +
      ' C860 ' + (668 + ribDy * 0.6).toFixed(1) +
      ' 970 ' + cabSagY.toFixed(1) +
      ' 1120 698' +
      ' C1190 694 1222 652 1252 634';
    els.cableOuter.setAttribute('d', cableD);
    els.cableInner.setAttribute('d', cableD);

    // Step 2+: subtle signal pulse glides from electrodes to recorder along the cable
    if (step >= 2) {
      const pulsePhase = (t * 0.65) % 1;
      let pt;
      if (pulsePhase < 0.72) {
        const u = pulsePhase / 0.72;
        pt = this.cubicPoint(
          { x: 730, y: cabStartY },
          { x: 860, y: 668 + ribDy * 0.6 },
          { x: 970, y: cabSagY },
          { x: 1120, y: 698 },
          u
        );
      } else {
        const u = (pulsePhase - 0.72) / 0.28;
        pt = this.cubicPoint(
          { x: 1120, y: 698 },
          { x: 1190, y: 694 },
          { x: 1222, y: 652 },
          { x: 1252, y: 634 },
          u
        );
      }
      els.cablePulse.setAttribute('cx', pt.x.toFixed(1));
      els.cablePulse.setAttribute('cy', pt.y.toFixed(1));
      els.cablePulse.setAttribute('opacity', (0.35 + 0.55 * effort).toFixed(2));
    } else {
      els.cablePulse.setAttribute('opacity', '0');
    }

    // 2. CONSEQUENCE: Unscaled recorder sweeps smoothly right while breathing continues
    const totalSweeps = t / this.sweepPeriod;
    const sweepIdx = Math.floor(totalSweeps);
    const sweepFrac = totalSweeps - sweepIdx; // [0, 1)
    const cursorX = this.paperX0 + sweepFrac * this.paperW;

    // Build unscaled muscle trace up to cursorX
    const maxSamples = Math.max(1, Math.floor(sweepFrac * this.sampleCount));
    let traceD = '';
    let lastX = this.paperX0;
    let lastY = this.baselineY;

    // Also compute the Step-3 window trace & its true geometric arc length (waveform length)
    const winStartFrac = Math.max(0, sweepFrac - 0.36);
    const winStartIdx = Math.floor(winStartFrac * this.sampleCount);
    let threadD = '';
    let threadStarted = false;
    let prevTX = 0;
    let prevTY = 0;
    let accumulatedLen = 0;

    for (let i = 0; i <= maxSamples; i++) {
      const s = i / this.sampleCount;
      const x = this.paperX0 + s * this.paperW;
      const y = this.baselineY + this.traceOffsetAt(s, sweepIdx);
      if (i === 0) {
        traceD = 'M' + x.toFixed(1) + ' ' + y.toFixed(1);
      } else {
        traceD += ' L' + x.toFixed(1) + ' ' + y.toFixed(1);
      }
      lastX = x;
      lastY = y;

      if (i >= winStartIdx) {
        const ty = y + 5.5; // thread lies right under the curve
        if (!threadStarted) {
          threadD = 'M' + x.toFixed(1) + ' ' + ty.toFixed(1);
          threadStarted = true;
        } else {
          threadD += ' L' + x.toFixed(1) + ' ' + ty.toFixed(1);
          const dx = x - prevTX;
          const dy = ty - prevTY;
          accumulatedLen += Math.sqrt(dx * dx + dy * dy);
        }
        prevTX = x;
        prevTY = ty;
      }
    }

    // Add exact fractional endpoint at cursorX so the pen glides smoothly between samples
    const endY = this.baselineY + this.traceOffsetAt(sweepFrac, sweepIdx);
    traceD += ' L' + cursorX.toFixed(1) + ' ' + endY.toFixed(1);
    if (threadStarted) {
      const endTY = endY + 5.5;
      threadD += ' L' + cursorX.toFixed(1) + ' ' + endTY.toFixed(1);
      const dx = cursorX - prevTX;
      const dy = endTY - prevTY;
      accumulatedLen += Math.sqrt(dx * dx + dy * dy);
      prevTX = cursorX;
      prevTY = endTY;
    }

    els.tracePath.setAttribute('d', traceD);
    els.cursor.setAttribute('transform', 'translate(' + cursorX.toFixed(1) + ' 0)');
    els.penTip.setAttribute('cy', endY.toFixed(1));

    // Gently move roller rib markings to show continuous paper feed
    const rollerShift = ((t * 14) % 24) - 12;
    els.rollerLeft.setAttribute('transform', 'translate(0 ' + rollerShift.toFixed(1) + ')');
    els.rollerRight.setAttribute('transform', 'translate(0 ' + rollerShift.toFixed(1) + ')');

    // 3. STEP 3 ONLY: Orange thread along the curve, pulled out straight at the paper's end
    if (step >= 3) {
      const sinceStep3 = Math.max(0, t - this.step3Start);
      const reveal = Math.min(1, sinceStep3 / 0.45);
      els.threadGroup.setAttribute('visibility', 'visible');
      els.threadGroup.setAttribute('opacity', reveal.toFixed(3));

      // Active window bracket above the traced segment
      const winX0 = this.paperX0 + winStartFrac * this.paperW;
      const winX1 = Math.max(winX0 + 8, cursorX);
      els.windowBracket.setAttribute(
        'd',
        'M' + winX0.toFixed(1) + ' 585 L' + winX0.toFixed(1) + ' 579 L' +
        winX1.toFixed(1) + ' 579 L' + winX1.toFixed(1) + ' 585'
      );

      // Thread under the trace inside the window
      els.threadCurve.setAttribute('d', threadD || ('M' + cursorX.toFixed(1) + ' ' + (endY + 5.5).toFixed(1)));

      // Smoothly connect from cursor's thread tail to the right-edge guide pulley
      const tailY = Math.max(582, Math.min(664, endY + 5.5));
      els.threadExit.setAttribute(
        'd',
        'M' + cursorX.toFixed(1) + ' ' + tailY.toFixed(1) +
        ' C' + Math.min(1735, cursorX + 35).toFixed(1) + ' ' + tailY.toFixed(1) +
        ' 1732 624 1764 624'
      );

      // Map accumulated geometric curve length in the window to the pulled-out straight hanging thread
      // Clamped cleanly inside y = 656..776 so the bob never collides with trolley bottom or floor
      const pulledLen = Math.max(22, Math.min(138, 16 + accumulatedLen * 0.24));
      const bobY = 634 + pulledLen;
      els.threadStraight.setAttribute('y2', bobY.toFixed(1));
      els.threadBob.setAttribute('transform', 'translate(1774 ' + bobY.toFixed(1) + ')');
    } else {
      els.threadGroup.setAttribute('opacity', '0');
      els.threadGroup.setAttribute('visibility', 'hidden');
    }

    // 4. QUIET AMBIENT MOTION: Night cloud drifts calmly across the moonlit window
    const cloudOffset = ((t * 4.5) % 420) - 90;
    els.cloud.setAttribute('transform', 'translate(' + cloudOffset.toFixed(1) + ' 0)');
  },

  dispose() {
    this.els = null;
  }
});

Scene.register('why-shannon', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#' + id);

    this.el = {
      curvePath: q('why-shannon-curve-path'),
      windowGroup: q('why-shannon-window-group'),
      windowBand: q('why-shannon-window-band'),
      windowLeft: q('why-shannon-window-left'),
      windowBracket: q('why-shannon-window-bracket'),
      cursorGroup: q('why-shannon-cursor-group'),
      cursorLine: q('why-shannon-cursor-line'),
      cursorTop: q('why-shannon-cursor-top'),
      cursorDot: q('why-shannon-cursor-dot'),
      binsGroup: q('why-shannon-bins-group'),
      bins: [
        q('why-shannon-bin-0'),
        q('why-shannon-bin-1'),
        q('why-shannon-bin-2'),
        q('why-shannon-bin-3'),
      ],
      lamp: q('why-shannon-lamp'),
      mechTorso: q('why-shannon-mech-torso'),
      mechHead: q('why-shannon-mech-head'),
      coolantFlow: q('why-shannon-coolant-flow'),
      cablePulses: q('why-shannon-cable-pulses'),
      led: q('why-shannon-led'),
    };

    // Strip geometry constants (true slide pixels inside viewBox)
    this.strip = {
      x0: 134,
      x1: 568,
      yTop: 608,
      yBot: 704,
      winFrac: 0.22,   // width of trailing sliding window as fraction of strip
      period: 12.0,    // seconds per constant-speed sweep across the strip
    };

    this.binGeom = {
      baseY: 777,
      maxH: 46,
      minH: 3,
    };

    // Build deterministic unscaled reconstructed voltage waveform:
    // Left third: steady in one voltage band (low spread -> 1 tall bin)
    // Middle third: moderate drift across two bands
    // Right third: wide oscillation across all four bands (high spread -> 4 fuller bins)
    const N = 140;
    this.samples = [];
    const parts = [];
    const { x0, x1, yTop, yBot } = this.strip;
    const spanX = x1 - x0;
    const spanY = yBot - yTop;

    for (let i = 0; i <= N; i++) {
      const u = i / N;
      let v; // normalized voltage in [0.05, 0.95], 0 = bottom, 1 = top
      if (u < 0.34) {
        // Steady regime: tightly clustered around band 2 (v ~ 0.62)
        v = 0.62 + 0.045 * Math.sin(u * 38) + 0.02 * Math.cos(u * 85);
      } else if (u < 0.62) {
        // Transition regime: drifts and ripples across bands 1 and 2
        const s = (u - 0.34) / 0.28;
        const env = 0.06 + 0.16 * s;
        v = 0.58 - 0.12 * s + env * Math.sin(u * 52) + 0.05 * Math.cos(u * 110);
      } else {
        // Broad-spread regime: traverses all four voltage bands
        const s = (u - 0.62) / 0.38;
        const env = 0.30 + 0.12 * Math.sin(s * Math.PI);
        v = 0.50 + env * Math.sin(u * 68) + 0.12 * Math.cos(u * 135) - 0.05 * Math.sin(u * 23);
      }

      if (v < 0.04) v = 0.04;
      if (v > 0.96) v = 0.96;

      const x = x0 + u * spanX;
      const y = yBot - v * spanY;
      // Assign to one of 4 equal bins: 0 (low) .. 3 (high)
      const binIdx = Math.min(3, Math.max(0, Math.floor(v * 4)));
      this.samples.push({ u, x, y, v, binIdx });
      parts.push((i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1));
    }

    if (this.el.curvePath) {
      this.el.curvePath.setAttribute('d', parts.join(' '));
    }

    this.currentStep = 1;
    this.stepStartT = 0;
  },

  step(n, api) {
    this.currentStep = Math.max(1, Math.min(3, n || 1));
    this.stepStartT = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !this.samples || this.samples.length === 0) return;

    const step = this.currentStep;
    const elapsed = Math.max(0, t - this.stepStartT);
    const smooth01 = (v) => {
      const c = Math.max(0, Math.min(1, v));
      return c * c * (3 - 2 * c);
    };

    // 1. Main movement: unscaled cursor sweeps right at constant display speed
    const { x0, x1, winFrac, period } = this.strip;
    const spanX = x1 - x0;
    const rawPhase = ((t % period) + period) % period;
    const frac = rawPhase / period; // 0..1 continuous loop
    // Slight margin at ends with gentle wrap opacity fade so sweep feels continuous
    const uCur = 0.02 + frac * 0.96;
    const wrapFade = Math.min(smooth01(frac / 0.04), smooth01((1 - frac) / 0.04));

    // Interpolate exact curve y at cursor uCur
    const N = this.samples.length - 1;
    const fIdx = uCur * N;
    const i0 = Math.min(N, Math.floor(fIdx));
    const i1 = Math.min(N, i0 + 1);
    const alpha = fIdx - i0;
    const cx = x0 + uCur * spanX;
    const cy = this.samples[i0].y * (1 - alpha) + this.samples[i1].y * alpha;

    if (el.cursorGroup) {
      el.cursorGroup.setAttribute('opacity', wrapFade.toFixed(3));
    }
    if (el.cursorLine) {
      el.cursorLine.setAttribute('x1', cx.toFixed(1));
      el.cursorLine.setAttribute('x2', cx.toFixed(1));
    }
    if (el.cursorTop) {
      const xL = (cx - 7).toFixed(1);
      const xR = (cx + 7).toFixed(1);
      const xC = cx.toFixed(1);
      el.cursorTop.setAttribute('points', `${xL},604 ${xR},604 ${xC},614`);
    }
    if (el.cursorDot) {
      el.cursorDot.setAttribute('cx', cx.toFixed(1));
      el.cursorDot.setAttribute('cy', cy.toFixed(1));
    }

    // 2. Step 2+: trailing sliding-window bracket glides along the strip behind cursor
    const showWindow = step >= 2;
    const winAlpha = !showWindow
      ? 0
      : step === 2
        ? smooth01(elapsed / 0.45) * wrapFade
        : wrapFade;

    if (el.windowGroup) {
      el.windowGroup.setAttribute('opacity', winAlpha.toFixed(3));
    }

    const uLeft = Math.max(0, uCur - winFrac);
    const wx0 = x0 + uLeft * spanX;
    const wWidth = Math.max(2, cx - wx0);

    if (showWindow) {
      if (el.windowBand) {
        el.windowBand.setAttribute('x', wx0.toFixed(1));
        el.windowBand.setAttribute('width', wWidth.toFixed(1));
      }
      if (el.windowLeft) {
        el.windowLeft.setAttribute('x1', wx0.toFixed(1));
        el.windowLeft.setAttribute('x2', wx0.toFixed(1));
      }
      if (el.windowBracket) {
        const bx0 = wx0.toFixed(1);
        const bx1 = cx.toFixed(1);
        el.windowBracket.setAttribute('d', `M${bx0} 703 L${bx0} 714 L${bx1} 714 L${bx1} 703`);
      }
    }

    // 3. Step 3: four voltage bins fill dynamically from the drawn curve inside [uLeft, uCur]
    const showBins = step >= 3;
    const binsAlpha = showBins ? smooth01(elapsed / 0.5) : 0;
    if (el.binsGroup) {
      el.binsGroup.setAttribute('opacity', binsAlpha.toFixed(3));
    }

    if (showBins) {
      const counts = [0, 0, 0, 0];
      let total = 0;
      const startIdx = Math.max(0, Math.floor(uLeft * N));
      const endIdx = Math.min(N, Math.ceil(uCur * N));

      for (let i = startIdx; i <= endIdx; i++) {
        counts[this.samples[i].binIdx] += 1;
        total += 1;
      }

      const { baseY, maxH, minH } = this.binGeom;
      for (let b = 0; b < 4; b++) {
        const bar = el.bins[b];
        if (!bar) continue;
        const prop = total > 0 ? counts[b] / total : 0;
        const h = minH + prop * (maxH - minH);
        const y = baseY - h;
        bar.setAttribute('y', y.toFixed(1));
        bar.setAttribute('height', h.toFixed(1));
        // Subtle accent highlight on bins currently populated inside the window
        bar.setAttribute('fill', prop > 0.08 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      }
    }

    // 4. Independent quiet movements (always running, natural rhythms)
    // Mechanic's inspection lamp sways gently like a pendulum
    if (el.lamp) {
      const swayDeg = 4.2 * Math.sin(t * 1.45) + 0.8 * Math.sin(t * 0.63 + 1.1);
      el.lamp.setAttribute('transform', `translate(1614 496) rotate(${swayDeg.toFixed(2)})`);
    }

    // Mechanic subtle breathing and upward inspection head nod
    if (el.mechTorso) {
      const breathY = 1.6 * Math.sin(t * 1.85 + 0.4);
      el.mechTorso.setAttribute('transform', `translate(0 ${breathY.toFixed(2)})`);
    }
    if (el.mechHead) {
      const nodDeg = 2.4 * Math.sin(t * 0.92 + 0.8);
      el.mechHead.setAttribute('transform', `translate(1700 606) rotate(${nodDeg.toFixed(2)})`);
    }

    // Coolant flow pulses along the underbody manifold
    if (el.coolantFlow) {
      const flowOffset = -(t * 28) % 32;
      el.coolantFlow.setAttribute('stroke-dashoffset', flowOffset.toFixed(1));
    }

    // Calm voltage-sample pulses traveling from monitored cell to trolley
    if (el.cablePulses) {
      const pulseOffset = -(t * 54) % 42;
      el.cablePulses.setAttribute('stroke-dashoffset', pulseOffset.toFixed(1));
    }

    // Subtle diagnostic trolley status LED pulse
    if (el.led) {
      const ledOn = Math.sin(t * 2.6) > -0.2;
      el.led.setAttribute('fill', ledOn ? 'var(--sk-blue-mid)' : 'var(--sk-pale-strong)');
    }
  },

  dispose() {
    this.el = null;
    this.samples = null;
  },
});

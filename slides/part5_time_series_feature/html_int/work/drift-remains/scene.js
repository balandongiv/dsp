Scene.register('drift-remains', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;

    this.el = {
      upperScroll: root.querySelector('#drift-remains-upper-scroll'),
      upperTicks: root.querySelector('#drift-remains-upper-ticks'),
      upperTrace: root.querySelector('#drift-remains-upper-trace'),
      lowerScroll: root.querySelector('#drift-remains-lower-scroll'),
      lowerTicks: root.querySelector('#drift-remains-lower-ticks'),
      lowerTrace: root.querySelector('#drift-remains-lower-trace'),
      lowerAssembly: root.querySelector('#drift-remains-lower-assembly'),
      rodLeft: root.querySelector('#drift-remains-rod-left'),
      rodRight: root.querySelector('#drift-remains-rod-right'),
      bubble: root.querySelector('#drift-remains-bubble'),
      cursor: root.querySelector('#drift-remains-cursor'),
      cursorDotUpper: root.querySelector('#drift-remains-cursor-dot-upper'),
      cursorDotLower: root.querySelector('#drift-remains-cursor-dot-lower'),
    };

    // Rod sub-elements so the pistons extend cleanly out of the cylinder seals
    this.el.rodLeftRect = this.el.rodLeft ? this.el.rodLeft.querySelector('rect') : null;
    this.el.rodLeftLine = this.el.rodLeft ? this.el.rodLeft.querySelector('line') : null;
    this.el.rodRightRect = this.el.rodRight ? this.el.rodRight.querySelector('rect') : null;
    this.el.rodRightLine = this.el.rodRight ? this.el.rodRight.querySelector('line') : null;

    if (this.el.rodLeftRect) this.el.rodLeftRect.setAttribute('y', '516');
    if (this.el.rodLeftLine) this.el.rodLeftLine.setAttribute('y1', '518');
    if (this.el.rodRightRect) this.el.rodRightRect.setAttribute('y', '516');
    if (this.el.rodRightLine) this.el.rodRightLine.setAttribute('y1', '518');

    // Exact geometry shared by traces, roadbed ticks, and cursor tracking rings
    this.geom = {
      xMin: 856,
      xMax: 1804,
      xMid: 1330,
      yUpperMid: 366,
      yLowerMid: 679,
      slope: -88 / 948,
      pressStartDy: -44,
      sampleDx: 24,
      ampPx: 9.5,
      scrollSpeed: 72,
      cursorMinX: 920,
      cursorMaxX: 1740,
    };

    // Shared coordinate mapping helpers
    this.xForIndex = (i) => this.geom.xMin + i * this.geom.sampleDx;
    this.yOnUpperSlope = (x) => this.geom.yUpperMid + this.geom.slope * (x - this.geom.xMid);
    this.yOnLowerSlope = (x) => this.geom.yLowerMid + this.geom.slope * (x - this.geom.xMid);

    // State for smooth step transitions
    this.state = {
      currentStep: 1,
      prevStep: 0,
      cursorLastX: this.geom.cursorMinX,
    };

    // Clear any previously built dynamic children
    const clearGroup = (g) => {
      if (!g) return;
      while (g.firstChild) g.removeChild(g.firstChild);
    };
    clearGroup(this.el.upperTicks);
    clearGroup(this.el.upperTrace);
    clearGroup(this.el.lowerTicks);
    clearGroup(this.el.lowerTrace);

    // Read teaching array from global Signals without any invented fallback
    const raw = (typeof Signals !== 'undefined' && Array.isArray(Signals.D)) ? Signals.D : [];
    const periodSamples = raw.length > 0 ? raw.length : 8;
    this.geom.periodPx = periodSamples * this.geom.sampleDx;

    // Build repeating roadside ticks along both sloping roadbeds (4 ticks per period)
    const tickSpacing = this.geom.periodPx / 4;
    const xEndBuild = this.geom.xMax + this.geom.periodPx + tickSpacing;
    const buildTicks = (group, ySlopeFn) => {
      if (!group) return;
      let d = '';
      for (let x = this.geom.xMin - tickSpacing; x <= xEndBuild; x += tickSpacing) {
        const yb = ySlopeFn(x);
        const rx = x.toFixed(1);
        d += `M${rx} ${(yb - 18).toFixed(1)} V${(yb - 12).toFixed(1)} `;
        d += `M${rx} ${(yb + 12).toFixed(1)} V${(yb + 18).toFixed(1)} `;
      }
      const path = document.createElementNS(svgNS, 'path');
      path.setAttribute('d', d.trim());
      path.setAttribute('fill', 'none');
      path.setAttribute('stroke', 'var(--sk-pale-border)');
      path.setAttribute('stroke-width', '2.5');
      path.setAttribute('stroke-linecap', 'round');
      group.appendChild(path);
    };

    buildTicks(this.el.upperTicks, this.yOnUpperSlope);
    buildTicks(this.el.lowerTicks, this.yOnLowerSlope);

    // Build periodic blue zigzag traces from Signals.D (mean-centred in code)
    if (raw.length > 0) {
      let sum = 0;
      for (let i = 0; i < raw.length; i += 1) sum += raw[i];
      const mean = sum / raw.length;

      const totalSteps = Math.ceil((this.geom.xMax - this.geom.xMin + this.geom.periodPx) / this.geom.sampleDx) + 2;

      const buildTrace = (group, ySlopeFn) => {
        if (!group) return;
        let d = '';
        for (let i = -1; i <= totalSteps; i += 1) {
          const idx = ((i % raw.length) + raw.length) % raw.length;
          const x = this.xForIndex(i);
          const centeredVal = raw[idx] - mean;
          const y = ySlopeFn(x) - centeredVal * this.geom.ampPx;
          d += (i === -1 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1) + ' ';
        }
        const path = document.createElementNS(svgNS, 'path');
        path.setAttribute('d', d.trim());
        path.setAttribute('fill', 'none');
        path.setAttribute('stroke', 'var(--sk-blue-mid)');
        path.setAttribute('stroke-width', '4');
        path.setAttribute('stroke-linecap', 'round');
        path.setAttribute('stroke-linejoin', 'round');
        group.appendChild(path);
      };

      buildTrace(this.el.upperTrace, this.yOnUpperSlope);
      buildTrace(this.el.lowerTrace, this.yOnLowerSlope);
    }

    // Apply initial pose immediately so data are visible on frame 0
    this.draw(api, 0, 0);
  },

  step(n, api) {
    if (!this.state) return;
    if (n !== this.state.currentStep) {
      this.state.prevStep = this.state.currentStep;
      this.state.currentStep = n;
    }
  },

  draw(api, t, dt) {
    if (!this.el || !this.geom || !this.state) return;

    const g = this.geom;
    const step = this.state.currentStep;
    const stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    const u = Math.max(0, t - stepStart);

    // 1. Continuous seamless scrolling along the exact slope vector (-1, -slope)
    const shift = ((t * g.scrollSpeed) % g.periodPx + g.periodPx) % g.periodPx;
    const scrollTx = -shift;
    const scrollTy = -g.slope * shift;
    const scrollTransform = `translate(${scrollTx.toFixed(2)} ${scrollTy.toFixed(2)})`;

    if (this.el.upperScroll) this.el.upperScroll.setAttribute('transform', scrollTransform);
    if (this.el.lowerScroll) this.el.lowerScroll.setAttribute('transform', scrollTransform);

    // 2. Hydraulic press downward shift in Step 1; seated at zero line (dy = 0) in Steps 2-3
    let lowerDy = 0;
    let pressJolt = 0;

    if (step <= 1) {
      const holdStart = 0.45;
      const moveDur = 2.0;
      if (u < holdStart) {
        lowerDy = g.pressStartDy;
      } else if (u < holdStart + moveDur) {
        const p = (u - holdStart) / moveDur;
        const eased = p < 0.5
          ? 4 * p * p * p
          : 1 - Math.pow(-2 * p + 2, 3) / 2;
        lowerDy = g.pressStartDy * (1 - eased);
        // Subtle fluid sway inside the level vial as the plate moves down
        pressJolt = -Math.sin(p * Math.PI) * 1.4;
      } else {
        const settleT = u - (holdStart + moveDur);
        if (settleT < 0.8) {
          lowerDy = Math.sin(settleT * Math.PI * 3.5) * Math.exp(-settleT * 6) * 1.2;
          pressJolt = Math.sin(settleT * Math.PI * 4) * Math.exp(-settleT * 5) * 1.1;
        } else {
          lowerDy = 0;
        }
      }
    }

    if (this.el.lowerAssembly) {
      this.el.lowerAssembly.setAttribute('transform', `translate(0 ${lowerDy.toFixed(2)})`);
    }

    // Keep both hydraulic piston rods seamlessly connected between cylinder seals and clevis joints
    const rodBottom = 590 + lowerDy;
    const rodHeight = Math.max(8, rodBottom - 516);
    const rodHeightStr = rodHeight.toFixed(2);
    const rodLineEndStr = (rodBottom - 2).toFixed(2);

    if (this.el.rodLeftRect) this.el.rodLeftRect.setAttribute('height', rodHeightStr);
    if (this.el.rodLeftLine) this.el.rodLeftLine.setAttribute('y2', rodLineEndStr);
    if (this.el.rodRightRect) this.el.rodRightRect.setAttribute('height', rodHeightStr);
    if (this.el.rodRightLine) this.el.rodRightLine.setAttribute('y2', rodLineEndStr);

    // 3. Spirit level bubble stays pinned to the high (right) side with organic micro-buoyancy
    const bubbleDrift = Math.sin(t * 2.1) * 1.0 + Math.sin(t * 4.7) * 0.35 + pressJolt;
    const bubbleX = Math.max(-2.4, Math.min(2.2, bubbleDrift));
    if (this.el.bubble) {
      this.el.bubble.setAttribute('transform', `translate(${bubbleX.toFixed(2)} 0)`);
    }

    // 4. Reference cursor traversing both strips in time alignment in Step 2
    let cursorOpacity = 0;
    let cursorX = this.state.cursorLastX;

    if (step === 2) {
      cursorOpacity = Math.min(1, u / 0.45);
      // 9.0 s seamless ping-pong cycle with clear holds at each end
      const cycle = 9.0;
      const phase = u % cycle;
      const easeInOut = (p) => (p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2);

      let frac = 0;
      if (phase < 0.3) {
        frac = 0;
      } else if (phase < 3.3) {
        frac = easeInOut((phase - 0.3) / 3.0);
      } else if (phase < 4.8) {
        frac = 1;
      } else if (phase < 7.8) {
        frac = 1 - easeInOut((phase - 4.8) / 3.0);
      } else {
        frac = 0;
      }

      cursorX = g.cursorMinX + frac * (g.cursorMaxX - g.cursorMinX);
      this.state.cursorLastX = cursorX;
    } else if (step === 3 && this.state.prevStep === 2) {
      // Smooth fade out when advancing from Step 2 to Step 3
      cursorOpacity = Math.max(0, 1 - u / 0.55);
    }

    if (this.el.cursor) {
      this.el.cursor.setAttribute('opacity', cursorOpacity.toFixed(3));
      this.el.cursor.setAttribute('transform', `translate(${cursorX.toFixed(2)} 0)`);
    }
    if (this.el.cursorDotUpper) {
      this.el.cursorDotUpper.setAttribute('cy', this.yOnUpperSlope(cursorX).toFixed(2));
    }
    if (this.el.cursorDotLower) {
      this.el.cursorDotLower.setAttribute('cy', (this.yOnLowerSlope(cursorX) + lowerDy).toFixed(2));
    }
  },

  dispose() {
    this.el = null;
    this.geom = null;
    this.state = null;
  },
});

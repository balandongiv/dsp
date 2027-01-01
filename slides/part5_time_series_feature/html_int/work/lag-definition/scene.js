Scene.register('lag-definition', {
  _state: null,

  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const q = (id) => api.slide.querySelector('#lag-definition-' + id);

    const makeEl = (tag, attrs, parent) => {
      const el = document.createElementNS(svgNS, tag);
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, String(attrs[k]));
        }
      }
      if (parent) parent.appendChild(el);
      return el;
    };

    const X0 = 240;
    const SLOT_W = 200;
    const N_SAMPLES = 6;
    const N_TICKS = 8;
    const FS_HZ = 1000;
    const DT_MS = 1000 / FS_HZ;
    const Y_ORIG_ZERO = 367;
    const Y_COPY_ZERO = 459;
    const Y_SCALE = 12;
    const WHEEL_R = 9;
    const T_CYCLE = 8.4;

    const indexToX = (i) => X0 + i * SLOT_W;
    const valueToOrigY = (v) => Y_ORIG_ZERO - v * Y_SCALE;
    const valueToCopyY = (v) => Y_COPY_ZERO - v * Y_SCALE;

    const wallBolts = q('wall-bolts');
    const origSlots = q('orig-slots');
    const origNotches = q('orig-notches');
    const origStems = q('orig-stems');
    const origDots = q('orig-dots');
    const copySlots = q('copy-slots');
    const copyNotches = q('copy-notches');
    const copyStems = q('copy-stems');
    const copyDots = q('copy-dots');
    const carriageRivets = q('carriage-rivets');
    const rulerTicks = q('ruler-ticks');
    const rulerLabels = q('ruler-labels');

    [
      wallBolts,
      origSlots,
      origNotches,
      origStems,
      origDots,
      copySlots,
      copyNotches,
      copyStems,
      copyDots,
      carriageRivets,
      rulerTicks,
      rulerLabels,
    ].forEach((g) => {
      if (g) g.textContent = '';
    });

    // Wall rail mounting bolts across full slide width
    for (let x = 80; x <= 1840; x += 220) {
      makeEl('circle', {
        cx: x,
        cy: 367,
        r: 4.5,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 2.2,
      }, wallBolts);
    }

    // Carriage base beam rivets
    for (let rx = 204; rx <= 1276; rx += 134) {
      makeEl('circle', {
        cx: rx,
        cy: 501,
        r: 2.2,
        fill: 'var(--sk-navy)',
      }, carriageRivets);
    }

    // Ruler ticks (0..7 ms major, half-ms minor) and 40 px tick numbers
    const tickLabels = [];
    for (let i = 0; i < N_TICKS; i++) {
      const tx = indexToX(i);
      makeEl('line', {
        x1: tx,
        y1: 609,
        x2: tx,
        y2: 623,
        stroke: 'var(--sk-navy)',
        'stroke-width': 3.5,
      }, rulerTicks);

      if (i < N_TICKS - 1) {
        const mx = tx + SLOT_W / 2;
        makeEl('line', {
          x1: mx,
          y1: 609,
          x2: mx,
          y2: 617,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 2.5,
        }, rulerTicks);
      }

      const lbl = makeEl('text', {
        x: tx,
        y: 672,
        'font-family': 'inherit',
        'font-size': 40,
        'font-weight': 650,
        fill: 'var(--sk-navy)',
        'text-anchor': 'middle',
      }, rulerLabels);
      lbl.textContent = String(i);
      tickLabels.push(lbl);
    }

    // Check global Signals; never invent fallback data
    const hasSignals = typeof Signals !== 'undefined' && Array.isArray(Signals.D) && Signals.D.length >= N_SAMPLES;
    if (hasSignals) {
      const data = Signals.D.slice(0, N_SAMPLES);
      for (let i = 0; i < data.length; i++) {
        const x = indexToX(i);
        const v = data[i];
        const oy = valueToOrigY(v);
        const cy = valueToCopyY(v);

        // Slot divider lines between samples
        if (i < data.length - 1) {
          const divX = x + SLOT_W / 2;
          makeEl('line', {
            x1: divX,
            y1: 334,
            x2: divX,
            y2: 400,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': 2,
            'stroke-dasharray': '5 5',
          }, origSlots);
          makeEl('line', {
            x1: divX,
            y1: 426,
            x2: divX,
            y2: 492,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': 2,
            'stroke-dasharray': '5 5',
          }, copySlots);
        }

        // Registration notches on stencil strip edges
        makeEl('line', {
          x1: x,
          y1: 328,
          x2: x,
          y2: 334,
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }, origNotches);
        makeEl('line', {
          x1: x,
          y1: 400,
          x2: x,
          y2: 406,
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }, origNotches);
        makeEl('line', {
          x1: x,
          y1: 420,
          x2: x,
          y2: 426,
          stroke: 'var(--sk-accent)',
          'stroke-width': 2.5,
        }, copyNotches);
        makeEl('line', {
          x1: x,
          y1: 492,
          x2: x,
          y2: 498,
          stroke: 'var(--sk-accent)',
          'stroke-width': 2.5,
        }, copyNotches);

        // Original fixed blue stems and dots
        makeEl('line', {
          x1: x,
          y1: Y_ORIG_ZERO,
          x2: x,
          y2: oy,
          stroke: i === 0 ? 'var(--sk-navy)' : 'var(--sk-blue-mid)',
          'stroke-width': i === 0 ? 5.5 : 5,
          'stroke-linecap': 'round',
        }, origStems);
        makeEl('circle', {
          cx: x,
          cy: oy,
          r: i === 0 ? 7.5 : 6.5,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
        }, origDots);

        // Copy orange stems and dots
        makeEl('line', {
          x1: x,
          y1: Y_COPY_ZERO,
          x2: x,
          y2: cy,
          stroke: 'var(--sk-accent)',
          'stroke-width': i === 0 ? 5.5 : 5,
          'stroke-linecap': 'round',
        }, copyStems);
        makeEl('circle', {
          cx: x,
          cy: cy,
          r: i === 0 ? 7.5 : 6.5,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
        }, copyDots);
      }
    }

    this._state = {
      X0,
      SLOT_W,
      DT_MS,
      WHEEL_R,
      T_CYCLE,
      hasSignals,
      currentStep: 1,
      phaseOffset: 0,
      lastT: null,
      lastPhase: null,
      lastLag: null,
      step2FadeStart: null,
      step1FadeStart: null,
      lastMsStr: '0 ms',
      lastMsAccent: false,
      lastActiveTick: -1,
      carriage: q('carriage'),
      wheels: [q('wheel-0'), q('wheel-1'), q('wheel-2'), q('wheel-3')],
      copyPlumb: q('copy-plumb'),
      caliperBand: q('caliper-band'),
      caliperRect: q('caliper-rect'),
      caliperRight: q('caliper-right'),
      rulerFill: q('ruler-fill'),
      rulerFillTop: q('ruler-fill-top'),
      rulerPointer: q('ruler-pointer'),
      dropPill1: q('drop-pill-1'),
      dropPill2: q('drop-pill-2'),
      rulerBead: q('ruler-bead'),
      origBossRing: q('orig-boss-ring'),
      copyBossRing: q('copy-boss-ring'),
      arrowShaft: q('arrow-shaft'),
      arrowHeadL: q('arrow-head-l'),
      arrowHeadR: q('arrow-head-r'),
      lag1Group: q('lag1-group'),
      lag2Group: q('lag2-group'),
      msGroup: q('ms-group'),
      msText: q('ms-text'),
      tickLabels,
    };
  },

  step(n, api) {
    const s = this._state;
    if (!s) return;
    const prevStep = s.currentStep;
    const tNow = api && typeof api.stepStarted === 'number' ? api.stepStarted : (s.lastT !== null ? s.lastT : 0);
    s.currentStep = n;

    if (n >= 2) {
      if (s.lastT === null) {
        // Direct jump to step 2 before any draw call
        s.phaseOffset = 0;
        s.step2FadeStart = -10;
        s.step1FadeStart = null;
      } else if (prevStep < 2) {
        // Smooth transition from step 1: if parked at lag 2, glide right back without jump
        s.step2FadeStart = tNow;
        s.step1FadeStart = null;
        if (s.lastLag !== null && Math.abs(s.lastLag - 2) < 0.002) {
          s.phaseOffset = ((7.15 - tNow) % s.T_CYCLE + s.T_CYCLE) % s.T_CYCLE;
        }
      }
    } else {
      if (prevStep >= 2 && s.lastT !== null) {
        s.step1FadeStart = tNow;
        s.step2FadeStart = null;
      } else if (s.lastT === null) {
        s.phaseOffset = 0;
        s.step2FadeStart = null;
        s.step1FadeStart = null;
      }
    }
  },

  draw(api, t, dt) {
    const s = this._state;
    if (!s) return;

    const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const easeInOutCubic = (x) => (x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2);

    const T = s.T_CYCLE;
    const phase = ((t + s.phaseOffset) % T + T) % T;

    // 8.4 s cycle:
    // 0.00..0.85 hold 0
    // 0.85..1.75 glide 0 -> 1
    // 1.75..2.85 hold 1 (1.10 s stop)
    // 2.85..3.75 glide 1 -> 2
    // 3.75..7.15 hold 2 (3.40 s hold)
    // 7.15..8.40 glide 2 -> 0
    let lag = 0;
    let settlePx = 0;
    let movingForward = true;

    if (phase < 0.85) {
      lag = 0;
    } else if (phase < 1.75) {
      lag = easeInOutCubic((phase - 0.85) / 0.9);
    } else if (phase < 2.85) {
      lag = 1;
      const since = phase - 1.75;
      if (since < 0.38) settlePx = 1.6 * Math.exp(-11 * since) * Math.sin(24 * since);
    } else if (phase < 3.75) {
      lag = 1 + easeInOutCubic((phase - 2.85) / 0.9);
    } else if (phase < 7.15) {
      lag = 2;
      const since = phase - 3.75;
      if (since < 0.38) settlePx = 1.8 * Math.exp(-11 * since) * Math.sin(24 * since);
    } else {
      lag = 2 * (1 - easeInOutCubic((phase - 7.15) / 1.25));
      movingForward = false;
    }

    s.lastT = t;
    s.lastPhase = phase;
    s.lastLag = lag;

    const shiftPx = lag * s.SLOT_W + settlePx;
    const xCopy1 = s.X0 + shiftPx;
    const wheelDeg = (shiftPx / s.WHEEL_R) * (180 / Math.PI);

    // Move carriage & roll spoked wheels cleanly without slipping
    s.carriage.setAttribute('transform', 'translate(' + shiftPx.toFixed(2) + ' 0)');
    const rotStr = 'rotate(' + wheelDeg.toFixed(2) + ')';
    for (let i = 0; i < 4; i++) {
      s.wheels[i].setAttribute('transform', rotStr);
    }

    // Orange plumb line and ruler pointer
    const xCopyStr = xCopy1.toFixed(2);
    s.copyPlumb.setAttribute('x1', xCopyStr);
    s.copyPlumb.setAttribute('x2', xCopyStr);
    s.rulerPointer.setAttribute('transform', 'translate(' + xCopyStr + ' 0)');

    // Ruler orange highlighted span
    const fillW = Math.max(0, shiftPx).toFixed(2);
    s.rulerFill.setAttribute('width', fillW);
    s.rulerFillTop.setAttribute('width', fillW);

    // Step 2 flat time-axis caliper band
    let caliperAlpha = 0;
    if (s.currentStep >= 2) {
      caliperAlpha = s.step2FadeStart === null ? 1 : clamp((t - s.step2FadeStart) / 0.5, 0, 1);
    } else if (s.step1FadeStart !== null) {
      caliperAlpha = clamp(1 - (t - s.step1FadeStart) / 0.4, 0, 1);
    }
    const bandAlpha = caliperAlpha * clamp(shiftPx / 24, 0, 1);
    s.caliperBand.setAttribute('opacity', bandAlpha.toFixed(3));
    s.caliperRect.setAttribute('width', fillW);
    s.caliperRight.setAttribute('x1', xCopyStr);
    s.caliperRight.setAttribute('x2', xCopyStr);

    // Dimension arrow shaft & arrowheads
    const shaftAlpha = clamp((shiftPx - 20) / 28, 0, 1);
    const arrowScale = clamp(shiftPx / 48, 0, 1);
    const xShaftStart = s.X0 + 18;
    const xShaftEnd = Math.max(xShaftStart, xCopy1 - 18);
    s.arrowShaft.setAttribute('x1', xShaftStart.toFixed(2));
    s.arrowShaft.setAttribute('x2', xShaftEnd.toFixed(2));
    s.arrowShaft.setAttribute('opacity', (shiftPx > 36 ? 1 : shaftAlpha).toFixed(3));
    s.arrowHeadL.setAttribute('transform', 'translate(' + s.X0 + ' 570) scale(' + arrowScale.toFixed(3) + ')');
    s.arrowHeadL.setAttribute('opacity', arrowScale.toFixed(3));
    s.arrowHeadR.setAttribute('transform', 'translate(' + xCopyStr + ' 570) scale(' + arrowScale.toFixed(3) + ')');
    s.arrowHeadR.setAttribute('opacity', arrowScale.toFixed(3));

    // Sample count plate '1' while parked at slot 1
    let lag1Alpha = 0;
    if (phase >= 1.72 && phase <= 2.95) {
      if (phase < 1.90) lag1Alpha = (phase - 1.72) / 0.18;
      else if (phase > 2.80) lag1Alpha = 1 - (phase - 2.80) / 0.15;
      else lag1Alpha = 1;
    }
    const arrowMidX = s.X0 + shiftPx * 0.5;
    s.lag1Group.setAttribute('transform', 'translate(' + arrowMidX.toFixed(2) + ' 570)');
    s.lag1Group.setAttribute('opacity', clamp(lag1Alpha, 0, 1).toFixed(3));

    // 'Lag 2 samples' label ONLY when the carriage is at slot 2
    let lag2Alpha = 0;
    if (phase >= 3.74 && phase <= 7.22) {
      if (phase < 3.92) lag2Alpha = (phase - 3.74) / 0.18;
      else if (phase > 7.10) lag2Alpha = 1 - (phase - 7.10) / 0.12;
      else lag2Alpha = 1;
    }
    s.lag2Group.setAttribute('transform', 'translate(' + arrowMidX.toFixed(2) + ' 570)');
    s.lag2Group.setAttribute('opacity', clamp(lag2Alpha, 0, 1).toFixed(3));

    // Calculate live displayed lag in samples and ms
    let dispSamples = 0;
    if (movingForward) {
      if (phase >= 3.73) dispSamples = 2;
      else if (phase >= 1.73) dispSamples = 1;
      else dispSamples = 0;
    } else {
      dispSamples = Math.round(lag);
    }
    const dispMs = dispSamples * s.DT_MS;
    const msStr = String(Math.round(dispMs)) + ' ms';
    const msAccent = dispSamples === 2;

    s.msGroup.setAttribute('transform', 'translate(' + xCopyStr + ' 0)');
    if (msStr !== s.lastMsStr) {
      s.msText.textContent = msStr;
      s.lastMsStr = msStr;
    }
    if (msAccent !== s.lastMsAccent) {
      s.msText.setAttribute('fill', msAccent ? 'var(--sk-accent)' : 'var(--sk-navy)');
      s.lastMsAccent = msAccent;
    }

    // Highlight active reached tick number on ruler
    const activeTick = dispSamples > 0 ? dispSamples : -1;
    if (activeTick !== s.lastActiveTick) {
      for (let i = 0; i < s.tickLabels.length; i++) {
        s.tickLabels[i].setAttribute('fill', i === activeTick ? 'var(--sk-accent)' : 'var(--sk-navy)');
      }
      s.lastActiveTick = activeTick;
    }

    // Two unit displacement pills dropping down the orange plumb line to the ruler
    const updatePill = (el, tStart, dur, dropX) => {
      if (phase >= tStart && phase <= tStart + dur) {
        const u = (phase - tStart) / dur;
        const py = 505 + u * u * (604 - 505);
        const alpha = u < 0.15 ? u / 0.15 : (u > 0.85 ? (1 - u) / 0.15 : 1);
        el.setAttribute('x', (dropX - 7).toFixed(2));
        el.setAttribute('y', (py - 11).toFixed(2));
        el.setAttribute('opacity', clamp(alpha, 0, 1).toFixed(3));
      } else {
        el.setAttribute('opacity', '0');
      }
    };
    updatePill(s.dropPill1, 1.62, 0.36, s.X0 + s.SLOT_W);
    updatePill(s.dropPill2, 3.62, 0.36, s.X0 + 2 * s.SLOT_W);

    // Subtle continuous measuring bead traveling along ruler span 0 -> 2 ms during hold
    if (phase >= 4.05 && phase <= 7.05) {
      const u = ((phase - 4.05) % 1.5) / 1.5;
      const bx = s.X0 + easeInOutCubic(u) * (2 * s.SLOT_W);
      const alpha = u < 0.12 ? u / 0.12 : (u > 0.88 ? (1 - u) / 0.12 : 1);
      s.rulerBead.setAttribute('cx', bx.toFixed(2));
      s.rulerBead.setAttribute('opacity', alpha.toFixed(3));
    } else {
      s.rulerBead.setAttribute('opacity', '0');
    }

    // Independent gentle breathing rings on the two anchor bosses (always alive)
    const origWave = (t % 2.3) / 2.3;
    s.origBossRing.setAttribute('r', (6 + origWave * 8).toFixed(2));
    s.origBossRing.setAttribute('opacity', ((1 - origWave) * 0.55).toFixed(3));

    const copyWave = ((t + 0.85) % 1.9) / 1.9;
    s.copyBossRing.setAttribute('r', (6 + copyWave * 8).toFixed(2));
    s.copyBossRing.setAttribute('opacity', ((1 - copyWave) * 0.65).toFixed(3));
  },

  dispose() {
    this._state = null;
  },
});

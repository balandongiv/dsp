Scene.register('why-crest', {
  _refs: null,
  _step: 1,
  _prevStep: 0,
  _lastT: 0,
  _cableSamples: null,
  _lastBeltOffset: null,
  _lastStep2Op: null,
  _lastStep3Op: null,
  _lastLampOp: null,
  _lastHaloOp: null,

  setup(api) {
    if (!api || !api.slide) return;
    const q = (sel) => api.slide.querySelector(sel);

    this._refs = {
      rotor: q('#why-crest-rotor'),
      cage: q('#why-crest-cage'),
      ballSpins: [0, 1, 2, 3, 4, 5, 6, 7].map((i) => q(`#why-crest-ball-spin-${i}`)),
      step2Group: q('#why-crest-step2-group'),
      cageArc: q('#why-crest-cage-arc'),
      step3Group: q('#why-crest-step3-group'),
      refShaft: q('#why-crest-ref-shaft'),
      refCage: q('#why-crest-ref-cage'),
      fanBlades: q('#why-crest-fan-blades'),
      lugs: [0, 1, 2, 3].map((i) => q(`#why-crest-lug-${i}`)),
      pulleyUpper: q('#why-crest-pulley-upper'),
      pulleyLower: q('#why-crest-pulley-lower'),
      beltDashes: q('#why-crest-belt-dashes'),
      testShaftCap: q('#why-crest-test-shaft-cap'),
      lampLens: q('#why-crest-lamp-lens'),
      lampHalo: q('#why-crest-lamp-halo'),
      cableLine: q('#why-crest-cable-line'),
      pulses: [0, 1, 2].map((i) => q(`#why-crest-pulse-${i}`)),
    };

    this._step = 1;
    this._prevStep = 0;
    this._lastT = 0;
    this._lastBeltOffset = null;
    this._lastStep2Op = null;
    this._lastStep3Op = null;
    this._lastLampOp = null;
    this._lastHaloOp = null;

    this._cableSamples = this._sampleCable(this._refs.cableLine, 48);
    this._renderFrame(0, 0);
  },

  step(n, api) {
    const next = Math.max(1, Math.min(3, n | 0));
    if (next !== this._step) {
      this._prevStep = this._step;
      this._step = next;
    }
    if (api && typeof api.stepStarted === 'number') {
      this._renderFrame(this._lastT, api.stepStarted);
    } else {
      this._renderFrame(this._lastT, this._lastT);
    }
  },

  draw(api, t) {
    this._lastT = t;
    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    this._renderFrame(t, stepStarted);
  },

  dispose() {
    this._refs = null;
    this._cableSamples = null;
  },

  _sampleCable(pathEl, count) {
    if (pathEl && typeof pathEl.getTotalLength === 'function') {
      try {
        const total = pathEl.getTotalLength();
        const pts = new Array(count + 1);
        for (let i = 0; i <= count; i++) {
          const p = pathEl.getPointAtLength((i / count) * total);
          pts[i] = [p.x, p.y];
        }
        return pts;
      } catch (e) {
        // Fallback below
      }
    }
    const pts = [];
    for (let i = 0; i <= count; i++) {
      const u = i / count;
      if (u <= 0.5) {
        const s = u * 2;
        const m = 1 - s;
        pts.push([
          m * m * m * 581 + 3 * m * m * s * 581 + 3 * m * s * s * 646 + s * s * s * 653,
          m * m * m * 655 + 3 * m * m * s * 642 + 3 * m * s * s * 644 + s * s * s * 704,
        ]);
      } else {
        const s = (u - 0.5) * 2;
        const m = 1 - s;
        pts.push([
          m * m * m * 653 + 3 * m * m * s * 659 + 3 * m * s * s * 678 + s * s * s * 695,
          m * m * m * 704 + 3 * m * m * s * 754 + 3 * m * s * s * 712 + s * s * s * 712,
        ]);
      }
    }
    return pts;
  },

  _ease(x) {
    const c = Math.max(0, Math.min(1, x));
    return c * c * (3 - 2 * c);
  },

  _sampleAt(u) {
    const pts = this._cableSamples;
    const n = pts.length - 1;
    const pos = Math.max(0, Math.min(1, u)) * n;
    const idx = Math.min(n - 1, Math.floor(pos));
    const frac = pos - idx;
    const a = pts[idx];
    const b = pts[idx + 1];
    return [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac];
  },

  _renderFrame(t, stepStarted) {
    const r = this._refs;
    if (!r) return;

    const SHAFT_DEG_PER_SEC = 45;
    const R_IN_RACE = 142;
    const R_OUT_RACE = 196;
    const R_BALL = 27;
    const CAGE_RATIO = R_IN_RACE / (R_IN_RACE + R_OUT_RACE); // 0.420118
    const BALL_REL_RATIO = -(R_OUT_RACE / R_BALL); // exact zero-slip roll relative to cage

    const shaftDeg = t * SHAFT_DEG_PER_SEC;
    const cageDeg = shaftDeg * CAGE_RATIO;
    const ballRelDeg = cageDeg * BALL_REL_RATIO;
    const shaftRad = (shaftDeg * Math.PI) / 180;

    if (r.rotor) {
      r.rotor.setAttribute('transform', `rotate(${shaftDeg.toFixed(2)})`);
    }
    if (r.cage) {
      r.cage.setAttribute('transform', `rotate(${cageDeg.toFixed(2)})`);
    }
    const ballRot = `rotate(${ballRelDeg.toFixed(2)})`;
    for (let i = 0; i < r.ballSpins.length; i++) {
      const el = r.ballSpins[i];
      if (el) el.setAttribute('transform', ballRot);
    }

    // Drive-train on laboratory bench (exact shaft speed match)
    if (r.pulleyLower) {
      r.pulleyLower.setAttribute('transform', `translate(460 716) rotate(${shaftDeg.toFixed(2)})`);
    }
    if (r.pulleyUpper) {
      const upperDeg = shaftDeg * (16 / 12);
      r.pulleyUpper.setAttribute('transform', `translate(460 676) rotate(${upperDeg.toFixed(2)})`);
    }
    if (r.beltDashes) {
      const linearSpeed = 16 * ((SHAFT_DEG_PER_SEC * Math.PI) / 180);
      const offset = ((-t * linearSpeed) % 13).toFixed(2);
      if (offset !== this._lastBeltOffset) {
        r.beltDashes.setAttribute('stroke-dashoffset', offset);
        this._lastBeltOffset = offset;
      }
    }
    if (r.testShaftCap) {
      r.testShaftCap.setAttribute('transform', `translate(581 727) rotate(${shaftDeg.toFixed(2)})`);
    }
    if (r.fanBlades) {
      const fanShift = ((t * 14) % 11).toFixed(2);
      r.fanBlades.setAttribute('transform', `translate(0 ${fanShift})`);
    }

    // Coupling lugs in side-view projection
    for (let i = 0; i < r.lugs.length; i++) {
      const el = r.lugs[i];
      if (!el) continue;
      const th = shaftRad + (i * Math.PI) / 2;
      const front = Math.cos(th);
      const y = 716 + 17.5 * Math.sin(th) - 3;
      const op = front <= -0.18 ? 0 : Math.min(1, (front + 0.18) / 0.36);
      el.setAttribute('y', y.toFixed(2));
      el.setAttribute('opacity', op.toFixed(2));
    }

    // Quiet ambient instrument status lamp pulse (independent rhythm)
    const breath = 0.5 + 0.5 * Math.sin(t * ((Math.PI * 2) / 2.9));
    const lampOp = (0.48 + 0.52 * breath).toFixed(2);
    const haloOp = (0.72 + 0.28 * breath).toFixed(2);
    if (r.lampLens && lampOp !== this._lastLampOp) {
      r.lampLens.setAttribute('opacity', lampOp);
      this._lastLampOp = lampOp;
    }
    if (r.lampHalo && haloOp !== this._lastHaloOp) {
      r.lampHalo.setAttribute('opacity', haloOp);
      this._lastHaloOp = haloOp;
    }

    // Quiet steady signal pulses gliding along coaxial cable from accelerometer to case
    if (this._cableSamples) {
      const period = 3.4;
      for (let i = 0; i < r.pulses.length; i++) {
        const dot = r.pulses[i];
        if (!dot) continue;
        const u = ((t / period) + i / r.pulses.length) % 1;
        const pt = this._sampleAt(u);
        const edgeFade = Math.min(1, u / 0.12, (1 - u) / 0.12);
        dot.setAttribute('cx', pt[0].toFixed(1));
        dot.setAttribute('cy', pt[1].toFixed(1));
        dot.setAttribute('opacity', (0.85 * edgeFade).toFixed(2));
      }
    }

    // Step-gated indicators: completely hidden (opacity 0) before their step
    const elapsed = Math.max(0, t - stepStarted);
    let op2 = 0;
    let op3 = 0;
    if (this._step >= 2) {
      op2 = this._step === 2 && this._prevStep === 1 ? this._ease(elapsed / 0.5) : 1;
    }
    if (this._step >= 3) {
      op3 = this._step === 3 && this._prevStep === 2 ? this._ease(elapsed / 0.5) : 1;
    }

    const op2Str = op2.toFixed(2);
    if (r.step2Group && op2Str !== this._lastStep2Op) {
      r.step2Group.setAttribute('opacity', op2Str);
      this._lastStep2Op = op2Str;
    }
    if (r.cageArc && op2 > 0) {
      r.cageArc.setAttribute('transform', `rotate(${cageDeg.toFixed(2)})`);
    }

    const op3Str = op3.toFixed(2);
    if (r.step3Group && op3Str !== this._lastStep3Op) {
      r.step3Group.setAttribute('opacity', op3Str);
      this._lastStep3Op = op3Str;
    }
    if (op3 > 0) {
      if (r.refShaft) r.refShaft.setAttribute('transform', `rotate(${shaftDeg.toFixed(2)})`);
      if (r.refCage) r.refCage.setAttribute('transform', `rotate(${cageDeg.toFixed(2)})`);
    }
  },
});

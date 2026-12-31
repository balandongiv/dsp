Scene.register('equal-noise', {
  _refs: null,
  _step: 1,
  _transitionStart: 0,
  _fromBracket: 0.9,
  _fromImpact: 0.78,
  _fromSteady: 0.86,
  _curBracket: 0.9,
  _curImpact: 0.78,
  _curSteady: 0.86,
  _lastT: 0,

  _targets(stepNum) {
    if (stepNum <= 1) return { bracket: 0.95, impact: 0.78, steady: 0.86 };
    if (stepNum === 2) return { bracket: 0.85, impact: 1.0, steady: 0.82 };
    return { bracket: 1.0, impact: 1.0, steady: 1.0 };
  },

  _smoothstep(v) {
    const x = v < 0 ? 0 : v > 1 ? 1 : v;
    return x * x * (3 - 2 * x);
  },

  _arcPath(ox, oy, dir, r, halfRad) {
    const c = Math.cos(halfRad);
    const s = Math.sin(halfRad);
    const x = (ox + dir * r * c).toFixed(1);
    const y1 = (oy - r * s).toFixed(1);
    const y2 = (oy + r * s).toFixed(1);
    const rf = r.toFixed(1);
    const sweep = dir > 0 ? 1 : 0;
    return 'M' + x + ' ' + y1 + ' A' + rf + ' ' + rf + ' 0 0 ' + sweep + ' ' + x + ' ' + y2;
  },

  _el(tag, attrs, parent) {
    const ns = 'http://www.w3.org/2000/svg';
    const node = document.createElementNS(ns, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i += 1) {
        node.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  },

  _buildWorker(parent, idx) {
    const coatPalette = [
      'var(--sk-blue-mid)',
      'var(--sk-blue-band)',
      'var(--sk-pale-strong)',
      'var(--sk-blue-mid)',
      'var(--sk-pale-strong)',
      'var(--sk-blue-band)',
    ];
    const trouserPalette = [
      'var(--sk-blue-deep)',
      'var(--sk-blue-deep)',
      'var(--sk-blue-band)',
      'var(--sk-blue-band)',
      'var(--sk-blue-deep)',
      'var(--sk-blue-deep)',
    ];
    const coat = coatPalette[idx % coatPalette.length];
    const trouser = trouserPalette[idx % trouserPalette.length];
    const lightCoat = coat === 'var(--sk-pale-strong)';
    const sleeveFill = lightCoat ? 'var(--sk-card)' : coat;
    const altHair = idx % 2 === 1;

    const root = this._el('g', null, parent);
    this._el('ellipse', {
      cx: 0, cy: 2, rx: 22, ry: 4.5,
      fill: 'var(--sk-pale-border)', opacity: 0.42,
    }, root);

    const backLegPivot = this._el('g', { transform: 'translate(-2, -44)' }, root);
    const backLeg = this._el('g', null, backLegPivot);
    this._el('rect', {
      x: -5.5, y: 0, width: 11, height: 36, rx: 4.5,
      fill: trouser, stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
    }, backLeg);
    this._el('path', {
      d: 'M-6 33 H8 C12 33 14 36 14 40 V43 H-7 V36 Z',
      fill: 'var(--sk-navy)', stroke: 'var(--sk-navy)', 'stroke-width': 1.5, 'stroke-linejoin': 'round',
    }, backLeg);

    const backArmPivot = this._el('g', { transform: 'translate(2, -74)' }, root);
    const backArm = this._el('g', null, backArmPivot);
    this._el('rect', {
      x: -4.5, y: 0, width: 9, height: 27, rx: 4.5,
      fill: sleeveFill, stroke: 'var(--sk-navy)', 'stroke-width': 2.4,
    }, backArm);
    this._el('circle', {
      cx: 0, cy: 28, r: 4,
      fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 2,
    }, backArm);

    this._el('path', {
      d: 'M-11 -80 C-11 -84 11 -84 12 -78 L11 -42 H-11 Z',
      fill: coat, stroke: 'var(--sk-navy)', 'stroke-width': 3, 'stroke-linejoin': 'round',
    }, root);
    this._el('rect', {
      x: -10.5, y: -62, width: 21, height: 5.5,
      fill: 'var(--sk-pale-border)', opacity: 0.9,
    }, root);
    this._el('rect', {
      x: -11, y: -48, width: 22, height: 5, rx: 1.5,
      fill: 'var(--sk-navy)',
    }, root);
    this._el('rect', {
      x: -2, y: -48, width: 6, height: 5, rx: 1,
      fill: 'var(--sk-pale-strong)',
    }, root);
    this._el('rect', {
      x: 1, y: -74, width: 7, height: 7, rx: 1.5,
      fill: 'var(--sk-pale)', stroke: 'var(--sk-navy)', 'stroke-width': 1.8,
    }, root);

    const frontLegPivot = this._el('g', { transform: 'translate(2, -44)' }, root);
    const frontLeg = this._el('g', null, frontLegPivot);
    this._el('rect', {
      x: -5.5, y: 0, width: 11, height: 36, rx: 4.5,
      fill: trouser, stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
    }, frontLeg);
    this._el('path', {
      d: 'M-6 33 H8 C12 33 14 36 14 40 V43 H-7 V36 Z',
      fill: 'var(--sk-navy)', stroke: 'var(--sk-navy)', 'stroke-width': 1.5, 'stroke-linejoin': 'round',
    }, frontLeg);

    this._el('rect', {
      x: -4, y: -88, width: 8, height: 9, rx: 2,
      fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 2.5,
    }, root);
    this._el('circle', {
      cx: 1, cy: -98, r: 12.2,
      fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 3,
    }, root);
    this._el('circle', { cx: 8, cy: -99, r: 1.6, fill: 'var(--sk-navy)' }, root);
    this._el('path', {
      d: 'M12.5 -98 L15 -96 L12.5 -94.5',
      fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': 2, 'stroke-linecap': 'round', 'stroke-linejoin': 'round',
    }, root);

    if (altHair) {
      this._el('path', {
        d: 'M-11 -99 C-12 -113 8 -114 11 -103 C5 -106 -4 -105 -8 -95 Z',
        fill: 'var(--sk-navy)',
      }, root);
      this._el('circle', {
        cx: -13, cy: -99, r: 5.5,
        fill: 'var(--sk-navy)',
      }, root);
    } else {
      this._el('path', {
        d: 'M-11 -99 C-12 -113 10 -114 12 -102 C6 -106 -5 -105 -9 -94 Z',
        fill: 'var(--sk-navy)',
      }, root);
    }

    this._el('path', {
      d: 'M-2 -111 C-9 -111 -10 -106 -4 -102',
      fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': 3.6, 'stroke-linecap': 'round',
    }, root);
    this._el('path', {
      d: 'M-2 -111 C1 -111 2 -108 1 -104',
      fill: 'none', stroke: 'var(--sk-navy)', 'stroke-width': 3.2, 'stroke-linecap': 'round',
    }, root);
    this._el('rect', {
      x: -7.5, y: -104.5, width: 10.5, height: 14.5, rx: 5.2,
      fill: 'var(--sk-blue-mid)', stroke: 'var(--sk-navy)', 'stroke-width': 2.6,
    }, root);
    this._el('rect', {
      x: -4.2, y: -100.5, width: 4, height: 6.5, rx: 2,
      fill: 'var(--sk-pale)',
    }, root);

    const frontArmPivot = this._el('g', { transform: 'translate(-1, -74)' }, root);
    const frontArm = this._el('g', null, frontArmPivot);
    this._el('rect', {
      x: -4.5, y: 0, width: 9, height: 27, rx: 4.5,
      fill: sleeveFill, stroke: 'var(--sk-navy)', 'stroke-width': 2.4,
    }, frontArm);
    this._el('circle', {
      cx: 0, cy: 28, r: 4,
      fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': 2,
    }, frontArm);

    return { root, backLeg, frontLeg, backArm, frontArm };
  },

  setup(api) {
    const slide = api && api.slide;
    if (!slide) return;

    const leftWavesHost = slide.querySelector('#equal-noise-left-waves');
    const rightHumHost = slide.querySelector('#equal-noise-right-hum-waves');
    const impactArcsHost = slide.querySelector('#equal-noise-impact-arcs');
    const workersHost = slide.querySelector('#equal-noise-workers');

    if (leftWavesHost) leftWavesHost.replaceChildren();
    if (rightHumHost) rightHumHost.replaceChildren();
    if (impactArcsHost) impactArcsHost.replaceChildren();
    if (workersHost) workersHost.replaceChildren();

    const leftWaves = [];
    for (let i = 0; i < 5; i += 1) {
      leftWaves.push(this._el('path', {
        fill: 'none', stroke: 'var(--sk-blue-mid)',
        'stroke-width': 4, 'stroke-linecap': 'round', opacity: 0,
      }, leftWavesHost));
    }

    const rightHumWaves = [];
    for (let i = 0; i < 4; i += 1) {
      rightHumWaves.push(this._el('path', {
        fill: 'none', stroke: 'var(--sk-blue-line)',
        'stroke-width': 3.2, 'stroke-linecap': 'round', opacity: 0,
      }, rightHumHost));
    }

    const impactArcs = [];
    const impactWidths = [7, 5.2, 3.8];
    for (let i = 0; i < 3; i += 1) {
      impactArcs.push(this._el('path', {
        fill: 'none', stroke: 'var(--sk-accent)',
        'stroke-width': impactWidths[i], 'stroke-linecap': 'round', opacity: 0,
      }, impactArcsHost));
    }

    const workers = [];
    for (let i = 0; i < 6; i += 1) {
      workers.push(this._buildWorker(workersHost, i));
    }

    this._refs = {
      leftRotor: slide.querySelector('#equal-noise-left-rotor'),
      rightRotor: slide.querySelector('#equal-noise-right-rotor'),
      hammer: slide.querySelector('#equal-noise-hammer'),
      impactBand: slide.querySelector('#equal-noise-impact-band'),
      impactFlash: slide.querySelector('#equal-noise-impact-flash'),
      meterLeftRing: slide.querySelector('#equal-noise-meter-left-ring'),
      meterRightRing: slide.querySelector('#equal-noise-meter-right-ring'),
      bracketLine: slide.querySelector('#equal-noise-bracket-line'),
      leftWaves,
      rightHumWaves,
      impactArcs,
      workers,
      leftWavesHost,
      rightHumHost,
      impactArcsHost,
      workersHost,
    };

    this._step = 1;
    const init = this._targets(1);
    this._fromBracket = init.bracket;
    this._fromImpact = init.impact;
    this._fromSteady = init.steady;
    this._curBracket = init.bracket;
    this._curImpact = init.impact;
    this._curSteady = init.steady;
    this._transitionStart = 0;
    this._lastT = 0;
  },

  step(n, api) {
    const clamped = n < 1 ? 1 : n > 3 ? 3 : n;
    this._fromBracket = this._curBracket;
    this._fromImpact = this._curImpact;
    this._fromSteady = this._curSteady;
    this._step = clamped;
    this._transitionStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : this._lastT;
  },

  draw(api, t) {
    const r = this._refs;
    if (!r) return;
    this._lastT = t;

    const start = (api && typeof api.stepStarted === 'number') ? api.stepStarted : this._transitionStart;
    const ease = this._smoothstep((t - start) / 0.65);
    const tgt = this._targets(this._step);

    const bracketW = this._fromBracket + (tgt.bracket - this._fromBracket) * ease;
    const impactW = this._fromImpact + (tgt.impact - this._fromImpact) * ease;
    const steadyW = this._fromSteady + (tgt.steady - this._fromSteady) * ease;

    this._curBracket = bracketW;
    this._curImpact = impactW;
    this._curSteady = steadyW;

    if (r.bracketLine) {
      r.bracketLine.setAttribute('opacity', (0.65 + 0.35 * bracketW).toFixed(3));
      r.bracketLine.setAttribute('stroke-width', (3.6 + 1.4 * bracketW).toFixed(2));
    }
    const ringOpacity = (0.18 + 0.52 * bracketW).toFixed(3);
    if (r.meterLeftRing) r.meterLeftRing.setAttribute('opacity', ringOpacity);
    if (r.meterRightRing) r.meterRightRing.setAttribute('opacity', ringOpacity);

    const rotorDeg = (t * 116) % 360;
    if (r.leftRotor) r.leftRotor.setAttribute('transform', 'rotate(' + rotorDeg.toFixed(1) + ')');
    if (r.rightRotor) r.rightRotor.setAttribute('transform', 'rotate(' + (-rotorDeg).toFixed(1) + ')');

    const strikePeriod = 4.2;
    const strikePhaseShift = 2.1;
    const u = ((((t + strikePhaseShift) % strikePeriod) + strikePeriod) % strikePeriod) / strikePeriod;
    let hammerDy = 0;
    if (u >= 0.72 && u < 0.82) {
      const k = (u - 0.72) / 0.10;
      hammerDy = -8 * Math.sin(k * Math.PI * 0.5);
    } else if (u >= 0.82 && u < 0.855) {
      const k = (u - 0.82) / 0.035;
      hammerDy = -8 + 41 * (k * k);
    } else if (u >= 0.855 && u < 0.885) {
      const k = (u - 0.855) / 0.030;
      hammerDy = 33 - 4 * Math.sin(k * Math.PI);
    } else if (u >= 0.885) {
      const k = (u - 0.885) / 0.115;
      hammerDy = 33 * (1 - this._smoothstep(k));
    }
    if (r.hammer) r.hammer.setAttribute('transform', 'translate(0,' + hammerDy.toFixed(2) + ')');

    const strikeMoment = strikePeriod * 0.855;
    const sinceStrike = ((((t + strikePhaseShift - strikeMoment) % strikePeriod) + strikePeriod) % strikePeriod);

    if (r.impactFlash) {
      if (sinceStrike < 0.28) {
        const fk = sinceStrike / 0.28;
        const fScale = 0.45 + 0.85 * this._smoothstep(fk);
        const fOp = (1 - fk) * impactW;
        r.impactFlash.setAttribute('transform', 'scale(' + fScale.toFixed(2) + ')');
        r.impactFlash.setAttribute('opacity', fOp.toFixed(3));
      } else {
        r.impactFlash.setAttribute('opacity', '0');
      }
    }

    if (r.impactBand) {
      if (sinceStrike < 0.42) {
        r.impactBand.setAttribute('opacity', ((1 - sinceStrike / 0.42) * impactW).toFixed(3));
      } else {
        r.impactBand.setAttribute('opacity', '0');
      }
    }

    const leftCount = r.leftWaves.length;
    const leftMinR = 16;
    const leftMaxR = 250;
    const leftRange = leftMaxR - leftMinR;
    const leftSpeed = 0.34;
    for (let i = 0; i < leftCount; i += 1) {
      const p = (((t * leftSpeed + i / leftCount) % 1) + 1) % 1;
      const rad = leftMinR + p * leftRange;
      const fadeIn = p < 0.1 ? p / 0.1 : 1;
      const fadeOut = p > 0.78 ? (1 - p) / 0.22 : 1;
      const op = fadeIn * fadeOut * (0.45 + 0.45 * steadyW);
      r.leftWaves[i].setAttribute('d', this._arcPath(498, 640, 1, rad, 0.24));
      r.leftWaves[i].setAttribute('opacity', op.toFixed(3));
    }

    const rightCount = r.rightHumWaves.length;
    const rightMinR = 18;
    const rightMaxR = 254;
    const rightRange = rightMaxR - rightMinR;
    const rightSpeed = 0.34;
    for (let i = 0; i < rightCount; i += 1) {
      const p = (((t * rightSpeed + i / rightCount + 0.18) % 1) + 1) % 1;
      const rad = rightMinR + p * rightRange;
      const fadeIn = p < 0.1 ? p / 0.1 : 1;
      const fadeOut = p > 0.78 ? (1 - p) / 0.22 : 1;
      const op = fadeIn * fadeOut * 0.46;
      r.rightHumWaves[i].setAttribute('d', this._arcPath(1426, 640, -1, rad, 0.22));
      r.rightHumWaves[i].setAttribute('opacity', op.toFixed(3));
    }

    const impactDelays = [0, 0.10, 0.20];
    const impactTravel = 1.05;
    for (let i = 0; i < r.impactArcs.length; i += 1) {
      const age = sinceStrike - impactDelays[i];
      if (age >= 0 && age <= impactTravel) {
        const p = age / impactTravel;
        const rad = 22 + p * 252;
        const fadeOut = p > 0.68 ? (1 - p) / 0.32 : 1;
        const op = fadeOut * impactW * (1 - i * 0.12);
        r.impactArcs[i].setAttribute('d', this._arcPath(1432, 650, -1, rad, 0.27));
        r.impactArcs[i].setAttribute('opacity', op.toFixed(3));
      } else {
        r.impactArcs[i].setAttribute('opacity', '0');
      }
    }

    const corridorLeft = -120;
    const corridorSpan = 2160;
    const walkSpeed = 56;
    const strideOmega = 4.6;
    for (let i = 0; i < r.workers.length; i += 1) {
      const w = r.workers[i];
      const raw = (180 + i * 360 + t * walkSpeed - corridorLeft) % corridorSpan;
      const x = ((raw + corridorSpan) % corridorSpan) + corridorLeft;
      const phase = t * strideOmega + i * 1.15;
      const swing = Math.sin(phase);
      const bob = Math.abs(swing) * 2.6;
      const legDeg = swing * 25;
      const armDeg = swing * 19;

      w.root.setAttribute('transform', 'translate(' + x.toFixed(1) + ',' + (802 - bob).toFixed(1) + ')');
      w.frontLeg.setAttribute('transform', 'rotate(' + legDeg.toFixed(1) + ')');
      w.backLeg.setAttribute('transform', 'rotate(' + (-legDeg).toFixed(1) + ')');
      w.frontArm.setAttribute('transform', 'rotate(' + (-armDeg).toFixed(1) + ')');
      w.backArm.setAttribute('transform', 'rotate(' + armDeg.toFixed(1) + ')');
    }
  },

  dispose() {
    if (this._refs) {
      if (this._refs.leftWavesHost) this._refs.leftWavesHost.replaceChildren();
      if (this._refs.rightHumHost) this._refs.rightHumHost.replaceChildren();
      if (this._refs.impactArcsHost) this._refs.impactArcsHost.replaceChildren();
      if (this._refs.workersHost) this._refs.workersHost.replaceChildren();
    }
    this._refs = null;
  },
});

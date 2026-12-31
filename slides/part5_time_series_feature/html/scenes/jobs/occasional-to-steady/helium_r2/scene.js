Scene.register('occasional-to-steady', {
  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#occasional-to-steady-' + id);

    this.NS = 'http://www.w3.org/2000/svg';
    this.el = {
      shutter: q('shutter'),
      latch: q('latch'),
      malletArm: q('mallet-arm'),
      cam: q('cam'),
      camPath: q('cam-path'),
      springPath: q('spring-path'),
      knockArcs: q('knock-arcs'),
      knockRing: q('knock-ring'),
      strikerPad: q('striker-pad'),
      tagSwing: q('tag-swing'),
      leaves: q('leaves'),
      wind1: q('wind-1'),
      wind2: q('wind-2'),
      wind3: q('wind-3'),
      grainsLeftGroup: q('grains-left'),
      grainsRightGroup: q('grains-right'),
      dryer: q('dryer'),
      drum: q('drum'),
      laundry1: q('laundry-1'),
      laundry2: q('laundry-2'),
      laundry3: q('laundry-3'),
      beltTread: q('belt-tread'),
      pulleyMotor: q('pulley-motor'),
      pulleyUpper: q('pulley-upper'),
      eccCollar: q('ecc-collar'),
      shakerRod: q('shaker-rod'),
      rodPinL: q('rod-pin-l'),
      panel: q('panel'),
      screw2: q('screw-2'),
      screw3: q('screw-3'),
      rattleTicks: q('rattle-ticks'),
      tickR1: q('tick-r1'),
      tickR2: q('tick-r2'),
      tickR3: q('tick-r3'),
      tickR4: q('tick-r4'),
    };

    // Physics constants shared across cam contour & motion
    this.PERIOD = 5.0;          // seconds per single-knock cycle
    this.DROP_START = 0.44;     // cam drop edge
    this.IMPACT_AT = 0.60;      // mallet hits shutter pad
    this.CATCH_AT = 1.05;       // cam rising ramp meets roller again
    this.PIVOT_X = 718;
    this.PIVOT_Y = 656;
    this.TAIL_LEN = 36;
    this.CAM_X = 776;
    this.CAM_Y = 688;
    this.ROLLER_R = 6;
    this.SPRING_AX = 674;
    this.SPRING_AY = 616;
    this.SPRING_PIN_LOCAL_Y = -40;

    // Build exact polar snail cam contour matching malletAngle(u)
    if (this.el.camPath) {
      const pts = [];
      const steps = 96;
      for (let i = 0; i < steps; i++) {
        const u = (i / steps) * this.PERIOD;
        const phi = (u / this.PERIOD) * Math.PI * 2;
        let r;
        if (u < this.DROP_START) {
          const s = u / this.DROP_START;
          const a = 5.5 + (12.0 - 5.5) * s;
          r = this._camRadiusForAngle(a);
        } else if (u < this.CATCH_AT) {
          r = 30.0; // recessed clearance sector during strike & rebound
        } else {
          const s = (u - this.CATCH_AT) / (this.PERIOD - this.CATCH_AT);
          const a = -23.0 + (5.5 - (-23.0)) * s;
          r = this._camRadiusForAngle(a);
        }
        const thetaLocal = Math.PI - phi;
        const px = +(Math.cos(thetaLocal) * r).toFixed(2);
        const py = +(Math.sin(thetaLocal) * r).toFixed(2);
        pts.push((i === 0 ? 'M' : 'L') + px + ' ' + py);
      }
      pts.push('Z');
      this.el.camPath.setAttribute('d', pts.join(' '));
    }

    // Build dust grains for both trays (24 each, deterministic layout)
    this.leftGrains = this._buildGrains(this.el.grainsLeftGroup, 344, 612, 740, 24, 1);
    this.rightGrains = this._buildGrains(this.el.grainsRightGroup, 1474, 1712, 740, 24, 2);

    this.currentStep = 1;
    this.stepBlendStart = 0;
    this.prevStep = 1;
    this.lastPadState = false;
    this.draw(api, 0, 0);
  },

  _camRadiusForAngle(deg) {
    const rad = (deg * Math.PI) / 180;
    const rx = this.PIVOT_X - this.TAIL_LEN * Math.sin(rad);
    const ry = this.PIVOT_Y + this.TAIL_LEN * Math.cos(rad);
    return Math.hypot(this.CAM_X - rx, this.CAM_Y - ry) - this.ROLLER_R;
  },

  _malletAngle(u) {
    // Returns mallet arm angle in degrees (negative = swung left toward shutter)
    if (u < this.DROP_START) {
      const s = u / this.DROP_START;
      return 5.5 + 6.5 * s;
    }
    if (u < this.IMPACT_AT) {
      const s = (u - this.DROP_START) / (this.IMPACT_AT - this.DROP_START);
      return 12.0 - 44.0 * (s * s);
    }
    if (u < this.CATCH_AT) {
      const tau = u - this.IMPACT_AT;
      // Elastic kick-back settling clear of the shutter at -23 deg
      return -23.0 - 9.0 * Math.exp(-5.5 * tau) * Math.cos(14.5 * tau);
    }
    const s = (u - this.CATCH_AT) / (this.PERIOD - this.CATCH_AT);
    return -23.0 + 28.5 * s;
  },

  _hash(n) {
    const x = Math.sin(n * 127.1 + 311.7) * 43758.5453123;
    return x - Math.floor(x);
  },

  _buildGrains(container, xMin, xMax, yBase, count, seed) {
    const grains = [];
    if (!container) return grains;
    while (container.firstChild) container.removeChild(container.firstChild);

    const colors = [
      'var(--sk-navy)',
      'var(--sk-blue-band)',
      'var(--sk-blue-mid)',
      'var(--sk-blue-line)',
    ];

    for (let i = 0; i < count; i++) {
      const r1 = this._hash(i + seed * 41);
      const r2 = this._hash(i * 3.1 + seed * 73);
      const r3 = this._hash(i * 5.7 + seed * 19);
      const x = xMin + (i / (count - 1)) * (xMax - xMin) + (r1 - 0.5) * 6;
      const y = yBase - (i % 3) * 3.2 - r2 * 2.5;
      const rad = 2.8 + r3 * 2.1;

      const node = document.createElementNS(this.NS, 'polygon');
      const sides = 5 + (i % 2);
      const poly = [];
      for (let k = 0; k < sides; k++) {
        const ang = (k / sides) * Math.PI * 2 + r1 * 1.4;
        const rr = rad * (0.78 + 0.32 * this._hash(i * 11 + k * 7 + seed));
        poly.push((Math.cos(ang) * rr).toFixed(1) + ',' + (Math.sin(ang) * rr).toFixed(1));
      }
      node.setAttribute('points', poly.join(' '));
      node.setAttribute('fill', colors[i % colors.length]);
      node.setAttribute('transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ')');
      container.appendChild(node);

      grains.push({
        el: node,
        x0: x,
        y0: y,
        amp: 0.6 + r2 * 0.65,
        drift: (r1 - 0.5) * 14,
        phase: r3 * Math.PI * 2,
        speed: 4.8 + r2 * 3.8,
        delay: r1 * 0.045,
        spin: (r3 - 0.5) * 260,
      });
    }
    return grains;
  },

  _buildSpringPath(x1, y1, x2, y2, coils) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const len = Math.hypot(dx, dy) || 1;
    const ux = dx / len;
    const uy = dy / len;
    const nx = -uy;
    const ny = ux;
    const lead = 6;
    const usable = Math.max(8, len - lead * 2);
    const amp = 7.5;

    let d = 'M' + x1.toFixed(1) + ' ' + y1.toFixed(1);
    d += ' L' + (x1 + ux * lead).toFixed(1) + ' ' + (y1 + uy * lead).toFixed(1);
    for (let i = 0; i < coils; i++) {
      const f = (i + 0.5) / coils;
      const side = i % 2 === 0 ? -amp : amp;
      const px = x1 + ux * (lead + f * usable) + nx * side;
      const py = y1 + uy * (lead + f * usable) + ny * side;
      d += ' L' + px.toFixed(1) + ' ' + py.toFixed(1);
    }
    d += ' L' + (x2 - ux * lead).toFixed(1) + ' ' + (y2 - uy * lead).toFixed(1);
    d += ' L' + x2.toFixed(1) + ' ' + y2.toFixed(1);
    return d;
  },

  _smoothstep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  },

  _leftGrainHop(tau, g) {
    // Ballistic knock-induced bounce sequence, fully settled between knocks
    if (tau < g.delay || tau > 1.75) return { dy: 0, dx: 0, rot: 0 };
    const t1 = tau - g.delay;
    const hPeak = 34 * g.amp;
    const b1Dur = 0.52 + 0.14 * g.amp;
    const b2Dur = b1Dur * 0.58;
    const b3Dur = b2Dur * 0.52;

    if (t1 < b1Dur) {
      const s = t1 / b1Dur;
      const dy = -4 * hPeak * s * (1 - s);
      return { dy, dx: g.drift * s * 0.65, rot: g.spin * s * 0.7 };
    }
    const t2 = t1 - b1Dur;
    if (t2 < b2Dur) {
      const s = t2 / b2Dur;
      const dy = -4 * (hPeak * 0.34) * s * (1 - s);
      return { dy, dx: g.drift * (0.65 + 0.25 * s), rot: g.spin * (0.7 + 0.22 * s) };
    }
    const t3 = t2 - b2Dur;
    if (t3 < b3Dur) {
      const s = t3 / b3Dur;
      const dy = -4 * (hPeak * 0.11) * s * (1 - s);
      return { dy, dx: g.drift * (0.9 + 0.1 * s), rot: g.spin * (0.92 + 0.08 * s) };
    }
    return { dy: 0, dx: g.drift, rot: g.spin };
  },

  step(n, api) {
    const next = Math.max(1, Math.min(2, n || 1));
    if (next !== this.currentStep) {
      this.prevStep = this.currentStep;
      this.currentStep = next;
      this.stepBlendStart = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    }
  },

  draw(api, t) {
    const el = this.el;
    if (!el.shutter) return;

    const u = ((t % this.PERIOD) + this.PERIOD) % this.PERIOD;
    // Time since most recent impact (handles wrap seamlessly)
    const tauImpact = u >= this.IMPACT_AT ? u - this.IMPACT_AT : u + (this.PERIOD - this.IMPACT_AT);

    // Smooth step 2 reveal factor (vibration marks & sustained emphasis)
    const stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const rawBlend = this._smoothstep(0, 0.55, t - stepStarted);
    const step2Factor = this.currentStep >= 2 ? rawBlend : (this.prevStep >= 2 ? 1 - rawBlend : 0);

    // ---- 1. LEFT: CAM, MALLET ARM, SPRING ----
    const camDeg = (u / this.PERIOD) * 360;
    el.cam.setAttribute('transform', 'translate(' + this.CAM_X + ' ' + this.CAM_Y + ') rotate(' + camDeg.toFixed(2) + ')');

    const malletDeg = this._malletAngle(u);
    el.malletArm.setAttribute('transform', 'translate(' + this.PIVOT_X + ' ' + this.PIVOT_Y + ') rotate(' + malletDeg.toFixed(2) + ')');

    // Spring stretches from wall anchor pin to moving pin on mallet handle
    const malletRad = (malletDeg * Math.PI) / 180;
    const pinX = this.PIVOT_X - this.SPRING_PIN_LOCAL_Y * Math.sin(malletRad);
    const pinY = this.PIVOT_Y + this.SPRING_PIN_LOCAL_Y * Math.cos(malletRad);
    el.springPath.setAttribute('d', this._buildSpringPath(this.SPRING_AX, this.SPRING_AY, pinX, pinY, 7));

    // ---- 2. LEFT: SHUTTER REBOUND, LATCH, IMPACT BURST ----
    let shutterRot = 0;
    let shutterDx = 0;
    let shutterDy = 0;
    let shutterSx = 1;
    let latchRot = 0;

    if (tauImpact < 1.85) {
      const env = Math.exp(-3.1 * tauImpact);
      const osc = Math.cos(13.8 * tauImpact);
      shutterRot = -5.6 * env * osc;
      shutterDx = -4.2 * env * Math.max(-0.3, osc);
      shutterDy = -2.2 * env * osc;
      // Brief hinged swing open revealing dark window gap
      const openWave = Math.max(0, Math.cos(9.2 * tauImpact)) * Math.exp(-2.8 * tauImpact);
      shutterSx = 1.0 - 0.12 * openWave;
      // Latch bar kicks sharply upward and clatters back
      latchRot = 38.0 * Math.exp(-4.6 * tauImpact) * Math.abs(Math.cos(11.0 * tauImpact));
    }
    el.shutter.setAttribute(
      'transform',
      'translate(334 572) translate(' + shutterDx.toFixed(2) + ' ' + shutterDy.toFixed(2) +
      ') rotate(' + shutterRot.toFixed(2) + ') scale(' + shutterSx.toFixed(3) + ' 1) translate(-334 -572)'
    );
    el.latch.setAttribute('transform', 'translate(636 638) rotate(' + latchRot.toFixed(2) + ')');

    // Orange knock shock arcs flare abruptly on impact, then disappear cleanly
    if (tauImpact < 0.56) {
      const s = tauImpact / 0.56;
      const op = Math.pow(1 - s, 1.5);
      const sc = 0.72 + 0.92 * Math.pow(s, 0.55);
      el.knockArcs.setAttribute('opacity', op.toFixed(3));
      el.knockArcs.setAttribute('transform', 'translate(618 566) scale(' + sc.toFixed(3) + ')');
      if (!this.lastPadState && tauImpact < 0.22) {
        el.strikerPad.setAttribute('fill', 'var(--sk-accent)');
        this.lastPadState = true;
      } else if (this.lastPadState && tauImpact >= 0.22) {
        el.strikerPad.setAttribute('fill', 'var(--sk-accent-soft)');
        this.lastPadState = false;
      }
    } else {
      el.knockArcs.setAttribute('opacity', '0');
      if (this.lastPadState) {
        el.strikerPad.setAttribute('fill', 'var(--sk-accent-soft)');
        this.lastPadState = false;
      }
    }

    // ---- 3. QUIET AMBIENT MOTION: WIND, TAG, LEAVES ----
    const windShift1 = ((t * 28) % 210) - 40;
    const windShift2 = ((t * 24 + 90) % 220) - 40;
    const windShift3 = ((t * 20 + 40) % 140) - 20;
    el.wind1.setAttribute('transform', 'translate(' + windShift1.toFixed(1) + ' ' + (Math.sin(t * 1.1) * 3).toFixed(1) + ')');
    el.wind1.setAttribute('opacity', (0.45 * Math.sin(Math.min(1, Math.max(0, (windShift1 + 40) / 210)) * Math.PI)).toFixed(2));
    el.wind2.setAttribute('transform', 'translate(' + windShift2.toFixed(1) + ' ' + (Math.cos(t * 0.9) * 3).toFixed(1) + ')');
    el.wind2.setAttribute('opacity', (0.42 * Math.sin(Math.min(1, Math.max(0, (windShift2 + 40) / 220)) * Math.PI)).toFixed(2));
    el.wind3.setAttribute('transform', 'translate(' + windShift3.toFixed(1) + ' 0)');
    el.wind3.setAttribute('opacity', (0.38 * Math.sin(Math.min(1, Math.max(0, (windShift3 + 20) / 140)) * Math.PI)).toFixed(2));

    const tagRot = 9 + Math.sin(t * 2.1) * 8 + Math.sin(t * 3.7) * 3;
    el.tagSwing.setAttribute('transform', 'translate(820 439) rotate(' + tagRot.toFixed(2) + ')');
    const leafRot = 2.5 + Math.sin(t * 1.7 + 0.6) * 4.5 + Math.cos(t * 2.9) * 1.8;
    el.leaves.setAttribute('transform', 'translate(0 -48) rotate(' + leafRot.toFixed(2) + ')');

    // ---- 4. LEFT DUST TRAY GRAINS (hop on knock, rest between strikes) ----
    for (let i = 0; i < this.leftGrains.length; i++) {
      const g = this.leftGrains[i];
      const hop = this._leftGrainHop(tauImpact, g);
      el.grainsLeftGroup.children[i].setAttribute(
        'transform',
        'translate(' + (g.x0 + hop.dx * 0.35).toFixed(1) + ' ' + (g.y0 + hop.dy).toFixed(1) +
        ') rotate(' + (hop.rot * 0.4).toFixed(1) + ')'
      );
    }

    // ---- 5. RIGHT: DRYER DRUM, MOTOR, BELT, ECCENTRIC WHEEL, SHAKER ROD ----
    const omegaUpper = 6.283; // 1.0 rev/s on eccentric pulley (6.3 shakes in one knock cycle!)
    const omegaMotor = omegaUpper * (38 / 18); // true no-slip belt ratio
    const thetaUpper = t * omegaUpper;
    const thetaMotor = t * omegaMotor;
    const upperDeg = (thetaUpper * 180) / Math.PI;
    const motorDeg = (thetaMotor * 180) / Math.PI;

    el.pulleyUpper.setAttribute('transform', 'translate(1364 598) rotate(' + upperDeg.toFixed(1) + ')');
    el.pulleyMotor.setAttribute('transform', 'translate(1352 706) rotate(' + motorDeg.toFixed(1) + ')');
    // Belt linear travel: v = omega * r
    const beltOffset = -(t * omegaUpper * 38) % 26;
    el.beltTread.setAttribute('stroke-dashoffset', beltOffset.toFixed(1));

    // Dryer subtle operational hum & spinning drum with tumbling laundry
    const dryerDy = Math.sin(t * 28.0) * 0.65;
    el.dryer.setAttribute('transform', 'translate(0 ' + dryerDy.toFixed(2) + ')');

    const drumDeg = (t * 68) % 360;
    el.drum.setAttribute('transform', 'translate(1143 624) rotate(' + drumDeg.toFixed(1) + ')');
    // Laundry tumbles gently inside drum
    const l1 = Math.sin(t * 1.9) * 14;
    const l2 = Math.cos(t * 2.3 + 1.0) * 16;
    const l3 = Math.sin(t * 2.7 + 2.1) * 14;
    el.laundry1.setAttribute('transform', 'rotate(' + l1.toFixed(1) + ')');
    el.laundry2.setAttribute('transform', 'rotate(' + l2.toFixed(1) + ')');
    el.laundry3.setAttribute('transform', 'rotate(' + l3.toFixed(1) + ')');

    // Off-center eccentric collar & pushrod driving loose sheet-metal panel
    const eccR = 11.0;
    const eccX = Math.cos(thetaUpper) * eccR;
    const eccY = Math.sin(thetaUpper) * eccR;
    el.eccCollar.setAttribute('cx', (1364 + eccX).toFixed(1));
    el.eccCollar.setAttribute('cy', (598 + eccY).toFixed(1));
    el.rodPinL.setAttribute('cx', (1390 + eccX).toFixed(1));
    el.rodPinL.setAttribute('cy', (598 + eccY * 0.25).toFixed(1));
    el.shakerRod.setAttribute('x', (1388 + eccX).toFixed(1));
    el.shakerRod.setAttribute('y', (592 + eccY * 0.22).toFixed(1));

    // ---- 6. RIGHT: LOOSE SHEET-METAL PANEL (relentless small rattles) ----
    const buzzA = Math.sin(t * 25.1);
    const buzzB = Math.cos(t * 37.7 + 0.8);
    const panelDx = eccX * 0.28 + buzzA * 2.1;
    const panelDy = eccY * 0.16 + buzzB * 1.6;
    const panelRot = Math.sin(t * 18.8 + 0.3) * 0.85 + eccY * 0.04;
    el.panel.setAttribute(
      'transform',
      'translate(1592 608) translate(' + panelDx.toFixed(2) + ' ' + panelDy.toFixed(2) +
      ') rotate(' + panelRot.toFixed(2) + ') translate(-1592 -608)'
    );

    // Two worn screws chatter softly in their loose holes
    el.screw2.setAttribute('transform', 'translate(1698 544) rotate(' + (Math.sin(t * 29.0) * 6).toFixed(1) + ')');
    el.screw3.setAttribute('transform', 'translate(1486 672) rotate(' + (Math.cos(t * 31.0) * 5).toFixed(1) + ')');

    // Step-2 textbook vibration lines highlight the continuous rattle while left rests
    el.rattleTicks.setAttribute('opacity', (step2Factor * (0.65 + 0.35 * Math.abs(Math.sin(t * 18.8)))).toFixed(2));
    const tickShift = Math.sin(t * 25.1) * 2.5;
    el.tickR1.setAttribute('transform', 'translate(' + tickShift.toFixed(1) + ' 0)');
    el.tickR2.setAttribute('transform', 'translate(' + (tickShift * 1.3).toFixed(1) + ' 0)');
    el.tickR3.setAttribute('transform', 'translate(' + (-tickShift).toFixed(1) + ' 0)');
    el.tickR4.setAttribute('transform', 'translate(' + (-tickShift * 1.3).toFixed(1) + ' 0)');

    // ---- 7. RIGHT DUST TRAY GRAINS (non-stop even bouncing) ----
    const energyGain = 1.0 + 0.18 * step2Factor;
    for (let i = 0; i < this.rightGrains.length; i++) {
      const g = this.rightGrains[i];
      const wave = Math.abs(Math.sin(t * g.speed + g.phase));
      const bounce = -Math.pow(wave, 0.72) * (9.5 + 10.5 * g.amp) * energyGain;
      const jitterX = Math.sin(t * (g.speed * 1.4) + g.phase * 2.1) * 2.6;
      const rot = Math.sin(t * g.speed + g.phase) * 42;
      el.grainsRightGroup.children[i].setAttribute(
        'transform',
        'translate(' + (g.x0 + jitterX).toFixed(1) + ' ' + (g.y0 + bounce).toFixed(1) +
        ') rotate(' + rot.toFixed(1) + ')'
      );
    }
  },

  dispose() {
    this.el = null;
    this.leftGrains = null;
    this.rightGrains = null;
  },
});

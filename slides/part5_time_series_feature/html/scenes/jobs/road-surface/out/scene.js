Scene.register('road-surface', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#road-surface-' + id);

    this.els = {
      wallTrack: q('wall-track'),
      floorSlab: q('floor-slab'),
      floorTop: q('floor-top'),
      floorRidgeBand: q('floor-ridge-band'),
      floorRidgeBase: q('floor-ridge-base'),
      floorJoints: q('floor-joints'),
      labelSmooth: q('label-smooth'),
      labelRough: q('label-rough'),
      shadow: q('cart-shadow'),
      springRear: q('spring-rear'),
      springFront: q('spring-front'),
      chassis: q('chassis'),
      crate1: q('crate-1'),
      crate2: q('crate-2'),
      axleRear: q('axle-rear'),
      axleFront: q('axle-front'),
      wheelRear: q('wheel-rear'),
      wheelFront: q('wheel-front'),
      cartLeader: q('cart-leader'),
      cartDot: q('cart-dot'),
    };

    // Build repeating concrete expansion joints and aggregate marks once
    const jointsG = this.els.floorJoints;
    if (jointsG && jointsG.childNodes.length === 0) {
      const tileW = 240;
      for (let i = 0; i < 10; i++) {
        const bx = i * tileW;
        const seam = document.createElementNS(svgNS, 'line');
        seam.setAttribute('x1', String(bx));
        seam.setAttribute('y1', '756');
        seam.setAttribute('x2', String(bx));
        seam.setAttribute('y2', '838');
        seam.setAttribute('stroke', 'var(--sk-pale-border)');
        seam.setAttribute('stroke-width', '2');
        jointsG.appendChild(seam);

        const dash1 = document.createElementNS(svgNS, 'line');
        dash1.setAttribute('x1', String(bx + 42));
        dash1.setAttribute('y1', '774');
        dash1.setAttribute('x2', String(bx + 76));
        dash1.setAttribute('y2', '774');
        dash1.setAttribute('stroke', 'var(--sk-pale-border)');
        dash1.setAttribute('stroke-width', '2');
        dash1.setAttribute('stroke-linecap', 'round');
        jointsG.appendChild(dash1);

        const dash2 = document.createElementNS(svgNS, 'line');
        dash2.setAttribute('x1', String(bx + 148));
        dash2.setAttribute('y1', '802');
        dash2.setAttribute('x2', String(bx + 174));
        dash2.setAttribute('y2', '802');
        dash2.setAttribute('stroke', 'var(--sk-pale-border)');
        dash2.setAttribute('stroke-width', '2');
        dash2.setAttribute('stroke-linecap', 'round');
        jointsG.appendChild(dash2);

        const dot = document.createElementNS(svgNS, 'circle');
        dot.setAttribute('cx', String(bx + 110));
        dot.setAttribute('cy', '786');
        dot.setAttribute('r', '2.5');
        dot.setAttribute('fill', 'var(--sk-pale-border)');
        jointsG.appendChild(dot);
      }
    }

    // Physical constants
    this.V = 150;          // Cart forward speed (px/s)
    this.V_BG = 36;        // Background wall parallax speed (px/s)
    this.R = 64;           // Wheel radius (px)
    this.X_REAR = 700;     // Rear axle nominal x
    this.X_FRONT = 980;    // Front axle nominal x
    this.Y_FLOOR = 755;    // Smooth floor surface y
    this.Y_AXLE = 691;     // Nominal axle y (Y_FLOOR - R)
    this.P = 76;           // Ridge wavelength (px)
    this.A = 14;           // Ridge height (px)

    this.currentStep = 1;
    this.step1Start = 0;
    this.roughStart = this.X_FRONT + this.V * 2.0; // First ridge arrives ~2s into step 1
    this.roughEnd = Infinity;
  },

  step(n, api) {
    const t0 = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    this.currentStep = n;

    if (n <= 1) {
      this.step1Start = t0;
      this.roughStart = this.X_FRONT + this.V * (t0 + 2.0);
      this.roughEnd = Infinity;
    } else {
      // Smoothly end the ridged stretch just ahead of the front wheel,
      // snapped to an integer number of ridge periods so the last ridge closes cleanly.
      const targetEnd = this.X_FRONT + this.V * (t0 + 1.15);
      if (!isFinite(this.roughStart) || this.roughStart > targetEnd - this.P * 8) {
        this.roughStart = targetEnd - this.P * 14;
      }
      const periods = Math.max(8, Math.round((targetEnd - this.roughStart) / this.P));
      this.roughEnd = this.roughStart + periods * this.P;
    }
  },

  ridgeHeight(worldX) {
    if (worldX <= this.roughStart || worldX >= this.roughEnd) return 0;
    const phase = ((worldX - this.roughStart) % this.P) / this.P;
    return this.A * (0.5 - 0.5 * Math.cos(2 * Math.PI * phase));
  },

  wheelLift(screenX, worldOffset) {
    const wx = screenX + worldOffset;
    if (wx + 24 <= this.roughStart || wx - 24 >= this.roughEnd) return 0;
    let best = 0;
    const R = this.R;
    for (let dx = -20; dx <= 20; dx += 10) {
      const h = this.ridgeHeight(wx + dx);
      if (h > 0) {
        const drop = R - Math.sqrt(R * R - dx * dx);
        const lift = h - drop;
        if (lift > best) best = lift;
      }
    }
    return best;
  },

  sprungEndOffset(screenX, worldOffset) {
    const wx = screenX + worldOffset;
    const P = this.P;
    const wf = (2 * Math.PI * this.V) / P; // Ridge excitation angular frequency

    if (wx <= this.roughStart) {
      return { y: 0, energy: 0 };
    }

    if (wx <= this.roughEnd) {
      const distIn = wx - this.roughStart;
      const ramp = Math.min(1, distIn / (P * 1.4));
      const smoothRamp = ramp * ramp * (3 - 2 * ramp);
      const phase = (2 * Math.PI * distIn) / P - 0.85;
      const primary = -5.5 - 8.2 * Math.sin(phase);
      const subHarmonic = -2.4 * Math.sin(phase * 0.43 + 0.6);
      return {
        y: (primary + subHarmonic) * smoothRamp,
        energy: smoothRamp,
      };
    }

    // Natural underdamped settling after rolling back onto smooth floor
    const distPast = wx - this.roughEnd;
    const dtAfter = distPast / this.V;
    if (dtAfter > 3.2) {
      return { y: 0, energy: 0 };
    }
    const endDist = this.roughEnd - this.roughStart;
    const endPhase = (2 * Math.PI * endDist) / P - 0.85;
    const yAtEnd = -5.5 - 8.2 * Math.sin(endPhase) - 2.4 * Math.sin(endPhase * 0.43 + 0.6);
    const decay = Math.exp(-1.75 * dtAfter);
    const ring = Math.cos(10.2 * dtAfter) * 0.72 + Math.sin(10.2 * dtAfter) * 0.28;
    return {
      y: yAtEnd * decay * ring,
      energy: decay,
    };
  },

  placeFloorLabel(el, x, halfW) {
    if (!el) return;
    // Keep plate strictly inside x = 108..1812 with smooth edge fade
    const minX = 116 + halfW;
    const maxX = 1804 - halfW;
    let opacity = 0;
    if (x > minX - 40 && x < maxX + 40) {
      const leftFade = Math.max(0, Math.min(1, (x - (minX - 40)) / 75));
      const rightFade = Math.max(0, Math.min(1, ((maxX + 40) - x) / 75));
      opacity = Math.min(leftFade, rightFade);
    }
    const clampedX = Math.max(minX, Math.min(maxX, x));
    el.setAttribute('transform', 'translate(' + clampedX.toFixed(1) + ' 814)');
    el.setAttribute('opacity', opacity.toFixed(3));
  },

  draw(api, t) {
    const els = this.els;
    if (!els || !els.wheelRear) return;

    const worldOffset = this.V * t;

    // 1. Background workshop wall slow parallax
    const wallShift = -((this.V_BG * t) % 1920);
    els.wallTrack.setAttribute('transform', 'translate(' + wallShift.toFixed(1) + ' 0)');

    // 2. Floor joints scroll at full cart speed
    const jointShift = -(worldOffset % 240);
    els.floorJoints.setAttribute('transform', 'translate(' + jointShift.toFixed(1) + ' 0)');

    // 3. Dynamic floor surface path (smooth concrete + round ridges)
    const sStart = this.roughStart - worldOffset;
    const sEnd = isFinite(this.roughEnd) ? this.roughEnd - worldOffset : 100000;
    const yF = this.Y_FLOOR;

    if (sEnd <= -16 || sStart >= 1936) {
      const flatTop = 'M -16 ' + yF + ' L 1936 ' + yF;
      els.floorTop.setAttribute('d', flatTop);
      els.floorSlab.setAttribute('d', flatTop + ' L 1936 864 L -16 864 Z');
      els.floorRidgeBand.setAttribute('d', 'M -100 900');
      els.floorRidgeBase.setAttribute('x1', '-100');
      els.floorRidgeBase.setAttribute('x2', '-100');
    } else {
      const a = Math.max(-16, sStart);
      const b = Math.min(1936, sEnd);
      let topD = 'M -16 ' + yF;
      if (a > -16) topD += ' L ' + a.toFixed(1) + ' ' + yF;

      let bandD = 'M ' + a.toFixed(1) + ' ' + yF;
      const stepPx = 6;
      for (let sx = a; sx < b; sx += stepPx) {
        const sy = yF - this.ridgeHeight(sx + worldOffset);
        const pt = ' L ' + sx.toFixed(1) + ' ' + sy.toFixed(1);
        topD += pt;
        bandD += pt;
      }
      const syEnd = yF - this.ridgeHeight(b + worldOffset);
      const endPt = ' L ' + b.toFixed(1) + ' ' + syEnd.toFixed(1);
      topD += endPt;
      bandD += endPt + ' L ' + b.toFixed(1) + ' ' + yF + ' Z';

      if (b < 1936) topD += ' L 1936 ' + yF;

      els.floorTop.setAttribute('d', topD);
      els.floorSlab.setAttribute('d', topD + ' L 1936 864 L -16 864 Z');
      els.floorRidgeBand.setAttribute('d', bandD);
      els.floorRidgeBase.setAttribute('x1', a.toFixed(1));
      els.floorRidgeBase.setAttribute('x2', b.toFixed(1));
    }

    // 4. Floor labels gliding with their respective floor stretches
    const labelRepeat = 1140;
    let smoothLabelX = -500;
    let roughLabelX = -500;

    if (this.currentStep <= 1) {
      // Smooth label sits ahead of the rough transition (exiting left)
      smoothLabelX = sStart - 520;
      // Rough label rides along the incoming & continuing rough stretch
      const firstRough = sStart + 250;
      if (firstRough >= 240) {
        roughLabelX = firstRough;
      } else {
        const k = Math.ceil((240 - firstRough) / labelRepeat);
        roughLabelX = firstRough + k * labelRepeat;
      }
    } else {
      // Rough label rides on the exiting rough stretch
      roughLabelX = sEnd - 250;
      // Smooth label enters right behind the rough stretch and repeats along smooth floor
      const firstSmooth = sEnd + 270;
      if (firstSmooth >= 260) {
        smoothLabelX = firstSmooth;
      } else {
        const k = Math.ceil((260 - firstSmooth) / labelRepeat);
        smoothLabelX = firstSmooth + k * labelRepeat;
      }
    }
    this.placeFloorLabel(els.labelSmooth, smoothLabelX, 142);
    this.placeFloorLabel(els.labelRough, roughLabelX, 126);

    // 5. Wheels: constant clockwise rotation (no slip) + individual ridge climb
    const wheelDeg = ((worldOffset / this.R) * (180 / Math.PI)) % 360;
    const liftRear = this.wheelLift(this.X_REAR, worldOffset);
    const liftFront = this.wheelLift(this.X_FRONT, worldOffset);
    const yAxleRear = this.Y_AXLE - liftRear;
    const yAxleFront = this.Y_AXLE - liftFront;

    els.axleRear.setAttribute('transform', 'translate(' + this.X_REAR + ' ' + yAxleRear.toFixed(1) + ')');
    els.axleFront.setAttribute('transform', 'translate(' + this.X_FRONT + ' ' + yAxleFront.toFixed(1) + ')');
    els.wheelRear.setAttribute('transform', 'rotate(' + wheelDeg.toFixed(2) + ')');
    els.wheelFront.setAttribute('transform', 'rotate(' + wheelDeg.toFixed(2) + ')');

    // 6. Sprung chassis bounce, pitch & coil spring compression
    const spRear = this.sprungEndOffset(this.X_REAR, worldOffset);
    const spFront = this.sprungEndOffset(this.X_FRONT, worldOffset);

    const chassisDy = 0.5 * (spRear.y + spFront.y);
    const chassisPitch = Math.atan2(spFront.y - spRear.y, this.X_FRONT - this.X_REAR) * (180 / Math.PI);
    els.chassis.setAttribute(
      'transform',
      'translate(0 ' + chassisDy.toFixed(2) + ') rotate(' + chassisPitch.toFixed(2) + ' 840 626)'
    );

    const yPerchRear = 636 + spRear.y;
    const ySeatRear = yAxleRear - 24;
    const scaleRear = Math.max(0.45, Math.min(1.45, (ySeatRear - yPerchRear) / 31));
    els.springRear.setAttribute(
      'transform',
      'translate(' + this.X_REAR + ' ' + yPerchRear.toFixed(1) + ') scale(1 ' + scaleRear.toFixed(3) + ')'
    );

    const yPerchFront = 636 + spFront.y;
    const ySeatFront = yAxleFront - 24;
    const scaleFront = Math.max(0.45, Math.min(1.45, (ySeatFront - yPerchFront) / 31));
    els.springFront.setAttribute(
      'transform',
      'translate(' + this.X_FRONT + ' ' + yPerchFront.toFixed(1) + ') scale(1 ' + scaleFront.toFixed(3) + ')'
    );

    // 7. Independent crate rattle driven by local chassis vibration energy
    const e1 = spRear.energy;
    const e2 = 0.45 * spRear.energy + 0.55 * spFront.energy;
    const wf = (2 * Math.PI * this.V) / this.P;

    const c1Dy = -Math.abs(Math.sin(wf * t * 1.07 + 0.4)) * 6.5 * e1;
    const c1Rot = Math.sin(wf * t * 0.91 + 1.1) * 2.2 * e1;
    els.crate1.setAttribute(
      'transform',
      'translate(0 ' + c1Dy.toFixed(2) + ') rotate(' + c1Rot.toFixed(2) + ' 713 558)'
    );

    const c2Dy = -Math.abs(Math.sin(wf * t * 1.18 + 1.9)) * 9.0 * e2;
    const c2Rot = Math.sin(wf * t * 1.04 + 2.4) * 3.1 * e2;
    els.crate2.setAttribute(
      'transform',
      'translate(0 ' + c2Dy.toFixed(2) + ') rotate(' + c2Rot.toFixed(2) + ' 871 558)'
    );

    // 8. Subtle ground shadow response & 'Same cart' leader tracking front axle
    const shadowRx = 236 - Math.max(0, -chassisDy) * 0.9;
    els.shadow.setAttribute('rx', shadowRx.toFixed(1));

    const dotY = yAxleFront - 11;
    els.cartLeader.setAttribute('y2', dotY.toFixed(1));
    els.cartDot.setAttribute('cy', dotY.toFixed(1));
  },

  dispose() {
    this.els = null;
  },
});

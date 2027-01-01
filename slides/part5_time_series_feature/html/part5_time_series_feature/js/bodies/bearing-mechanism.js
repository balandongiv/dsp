Scene.register('bearing-mechanism', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const svg = api.slide.querySelector('#bearing-mechanism-svg');
    const carrierRoot = api.slide.querySelector('#bearing-mechanism-carrier-dynamic');
    if (!svg || !carrierRoot) return;

    function el(tag, attrs, parent) {
      const node = document.createElementNS(NS, tag);
      if (attrs) {
        for (const k in attrs) {
          node.setAttribute(k, attrs[k]);
        }
      }
      if (parent) parent.appendChild(node);
      return node;
    }

    // Clear any prior dynamic nodes if setup is re-run
    while (carrierRoot.firstChild) {
      carrierRoot.removeChild(carrierRoot.firstChild);
    }

    const CX = 1390;
    const CY = 532;
    const NUM_WHEELS = 8;
    const R_TRACK = 212;
    const R_WHEEL = 26;
    const R_NOM = R_TRACK - R_WHEEL; // 186 px
    const DIP_MAX = 20;
    const NOTCH_HALF = 0.165; // ~9.45 deg angular half-width of dip

    // Build 8 identical wheel-and-spring-arm assemblies around the carrier
    const arms = [];
    for (let i = 0; i < NUM_WHEELS; i++) {
      const armGroup = el('g', {
        id: 'bearing-mechanism-arm-' + i,
      }, carrierRoot);

      // Fixed radial carrier strut extending from hub (r=48) to clevis (r=136)
      el('path', {
        d: 'M48 -11 L132 -8 L132 8 L48 11 Z',
        fill: 'var(--sk-pale)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3.5',
        'stroke-linejoin': 'round',
      }, armGroup);

      // Recessed slot on radial strut
      el('rect', {
        x: '64',
        y: '-3.5',
        width: '48',
        height: '7',
        rx: '3',
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '2',
      }, armGroup);

      // Fixed spring perch tab on main strut (at x=116)
      el('rect', {
        x: '112',
        y: '-14',
        width: '8',
        height: '28',
        rx: '2.5',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.5',
      }, armGroup);

      // Hinge ear for short trailing rocker arm (at x=128, y=-15)
      el('circle', {
        cx: '128',
        cy: '-15',
        r: '6.5',
        fill: 'var(--sk-pale-strong)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.5',
      }, armGroup);

      // Telescopic inner guide rod (slides smoothly as wheel dips)
      const guideRod = el('line', {
        x1: '118',
        y1: '0',
        x2: String(R_NOM),
        y2: '0',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': '4',
        'stroke-linecap': 'round',
      }, armGroup);

      // Dynamic helical coil spring path (opens when wheel dips into notch)
      const springPath = el('path', {
        d: 'M120 0 L160 0',
        fill: 'none',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3.2',
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
      }, armGroup);

      // Short hinged spring rocker link connecting hinge (128,-15) to wheel axle (r, 0)
      const rockerLink = el('line', {
        x1: '128',
        y1: '-15',
        x2: String(R_NOM),
        y2: '0',
        stroke: 'var(--sk-navy)',
        'stroke-width': '6',
        'stroke-linecap': 'round',
      }, armGroup);

      const rockerLinkInner = el('line', {
        x1: '128',
        y1: '-15',
        x2: String(R_NOM),
        y2: '0',
        stroke: 'var(--sk-pale)',
        'stroke-width': '2.2',
        'stroke-linecap': 'round',
      }, armGroup);

      // Hinge pin cap
      el('circle', {
        cx: '128',
        cy: '-15',
        r: '3',
        fill: 'var(--sk-navy)',
      }, armGroup);

      // Wheel assembly group (translates radially along arm x-axis)
      const wheelPos = el('g', {
        id: 'bearing-mechanism-wheel-pos-' + i,
        transform: 'translate(' + R_NOM + ' 0)',
      }, armGroup);

      // Rotating wheel body (spins without slip)
      const wheelSpin = el('g', {
        id: 'bearing-mechanism-wheel-spin-' + i,
      }, wheelPos);

      // Outer tire / steel tread
      el('circle', {
        cx: '0',
        cy: '0',
        r: String(R_WHEEL),
        fill: 'var(--sk-blue-band)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '3.8',
      }, wheelSpin);

      // Inner wheel rim
      el('circle', {
        cx: '0',
        cy: '0',
        r: '19.5',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.2',
      }, wheelSpin);

      // 6 crisp spokes so students clearly see rolling without slip
      for (let s = 0; s < 3; s++) {
        const ang = (s * Math.PI) / 3;
        const dx = Math.cos(ang) * 19.5;
        const dy = Math.sin(ang) * 19.5;
        el('line', {
          x1: (-dx).toFixed(2),
          y1: (-dy).toFixed(2),
          x2: dx.toFixed(2),
          y2: dy.toFixed(2),
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.8',
          'stroke-linecap': 'round',
        }, wheelSpin);
      }

      // Single subtle rim index marker dot (blue) to aid visual tracking of rotation
      el('circle', {
        cx: '14',
        cy: '0',
        r: '2.6',
        fill: 'var(--sk-blue-mid)',
      }, wheelSpin);

      // Wheel hub (stays over axle, highlights gently on notch pass)
      const hubCircle = el('circle', {
        cx: '0',
        cy: '0',
        r: '8.5',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '2.5',
      }, wheelPos);

      // Axle nut
      el('circle', {
        cx: '0',
        cy: '0',
        r: '3.2',
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': '1.6',
      }, wheelPos);

      arms.push({
        armGroup,
        guideRod,
        springPath,
        rockerLink,
        rockerLinkInner,
        wheelPos,
        wheelSpin,
        hubCircle,
      });
    }

    this._state = {
      CX,
      CY,
      NUM_WHEELS,
      R_TRACK,
      R_WHEEL,
      R_NOM,
      DIP_MAX,
      NOTCH_HALF,
      OMEGA: 0.275, // rad/s clockwise (~2.86 s between successive wheel passes)
      THETA_0: -0.34, // starts with wheel 2 approaching 6 o'clock cleanly
      step: 1,
      arms,
      hubRotor: api.slide.querySelector('#bearing-mechanism-hub-rotor'),
      lampDome: api.slide.querySelector('#bearing-mechanism-lamp-dome'),
      lampRays: api.slide.querySelector('#bearing-mechanism-lamp-rays'),
      lampPlunger: api.slide.querySelector('#bearing-mechanism-lamp-plunger'),
      cablePath: api.slide.querySelector('#bearing-mechanism-cable-path'),
      spacingGuide: api.slide.querySelector('#bearing-mechanism-spacing-guide'),
      spacingArc: api.slide.querySelector('#bearing-mechanism-spacing-arc'),
      spacingDotA: api.slide.querySelector('#bearing-mechanism-spacing-dot-a'),
      spacingDotB: api.slide.querySelector('#bearing-mechanism-spacing-dot-b'),
      cartTag: api.slide.querySelector('#bearing-mechanism-cart-tag'),
      oilDrop: api.slide.querySelector('#bearing-mechanism-oil-drop'),
    };
  },

  step(n, api) {
    if (!this._state) return;
    this._state.step = n;
  },

  draw(api, t, dt) {
    const st = this._state;
    if (!st) return;

    const TWO_PI = Math.PI * 2;
    const STEP_ANG = Math.PI / 4; // 45 degrees between adjacent wheels
    const SIX_OCLOCK = Math.PI / 2;

    // Steady clockwise carrier rotation
    const carrierAngle = st.THETA_0 + st.OMEGA * t;
    const carrierDeg = (carrierAngle * 180) / Math.PI;

    // Rotate central hub & keyed shaft with the carrier
    if (st.hubRotor) {
      st.hubRotor.setAttribute(
        'transform',
        'translate(' + st.CX + ' ' + st.CY + ') rotate(' + carrierDeg.toFixed(2) + ')'
      );
    }

    // Helper: build helical coil spring path from x=120 to x=endX
    function buildSpringD(endX, amp) {
      const startX = 120;
      const coils = 5;
      const span = endX - startX;
      const step = span / (coils * 2);
      let d = 'M' + startX.toFixed(1) + ' 0';
      for (let k = 0; k < coils * 2; k++) {
        const px = startX + (k + 0.5) * step;
        const py = k % 2 === 0 ? -amp : amp;
        d += ' L' + px.toFixed(1) + ' ' + py.toFixed(1);
      }
      d += ' L' + endX.toFixed(1) + ' 0';
      return d;
    }

    let maxDip = 0;
    let activeDipRatio = 0;

    // Update all 8 arms, springs, rocker links, and rolling wheels
    for (let i = 0; i < st.NUM_WHEELS; i++) {
      const arm = st.arms[i];
      const theta = carrierAngle + i * STEP_ANG;

      // Shortest signed angular distance to 6 o'clock (PI/2)
      let diff = ((theta - SIX_OCLOCK + Math.PI) % TWO_PI + TWO_PI) % TWO_PI - Math.PI;

      // Smooth cosine-squared dip inside the fixed notch
      let dip = 0;
      if (Math.abs(diff) < st.NOTCH_HALF) {
        const u = Math.abs(diff) / st.NOTCH_HALF;
        const c = Math.cos(0.5 * Math.PI * u);
        dip = st.DIP_MAX * c * c;
      }
      if (dip > maxDip) {
        maxDip = dip;
        activeDipRatio = dip / st.DIP_MAX;
      }

      const rWheel = st.R_NOM + dip;
      const armDeg = (theta * 180) / Math.PI;

      // Orient radial arm from center
      arm.armGroup.setAttribute(
        'transform',
        'translate(' + st.CX + ' ' + st.CY + ') rotate(' + armDeg.toFixed(2) + ')'
      );

      // Update guide rod and hinged rocker arm to new wheel radius
      const rStr = rWheel.toFixed(2);
      arm.guideRod.setAttribute('x2', rStr);
      arm.rockerLink.setAttribute('x2', rStr);
      arm.rockerLinkInner.setAttribute('x2', rStr);

      // Coil spring stretches ("opens") as wheel drops into notch
      // Slight narrowing of coil amplitude as it stretches adds natural spring realism
      const springEnd = rWheel - 26;
      const springAmp = 8.5 - 1.6 * (dip / st.DIP_MAX);
      arm.springPath.setAttribute('d', buildSpringD(springEnd, springAmp));

      // Move wheel radially outward into notch
      arm.wheelPos.setAttribute('transform', 'translate(' + rStr + ' 0)');

      // Roll without slip: wheel on inside of fixed ring spins counter-clockwise
      // Relative to carrier arm: phi_local = -(R_TRACK / R_WHEEL) * theta
      const spinDeg = -((st.R_TRACK / st.R_WHEEL) * theta * 180) / Math.PI;
      arm.wheelSpin.setAttribute('transform', 'rotate(' + spinDeg.toFixed(2) + ')');

      // Highlight the wheel hub in accent orange while it is engaging the notch
      arm.hubCircle.setAttribute(
        'fill',
        dip > 2.5 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)'
      );
    }

    // Consequence motion 1: Lamp flashes cleanly at each notch pass
    // Compute exact phase relative to 6 o'clock pass (pure function of t)
    const passPhase = (((carrierAngle - SIX_OCLOCK) % STEP_ANG) + STEP_ANG) % STEP_ANG;
    const tSincePass = passPhase / st.OMEGA;
    const passPeriod = STEP_ANG / st.OMEGA;

    // Flash ramps up sharply as wheel enters notch and decays cleanly after pass
    let flash = 0;
    if (activeDipRatio > 0.15) {
      flash = Math.max(flash, Math.min(1, activeDipRatio * 1.25));
    }
    if (tSincePass < 0.75) {
      flash = Math.max(flash, Math.exp(-tSincePass * 4.2));
    } else if (passPeriod - tSincePass < 0.12) {
      const pre = 1 - (passPeriod - tSincePass) / 0.12;
      flash = Math.max(flash, pre * 0.45);
    }

    if (st.lampDome) {
      st.lampDome.setAttribute(
        'fill',
        flash > 0.35 ? 'var(--sk-accent)' : flash > 0.12 ? 'var(--sk-accent-soft)' : 'var(--sk-pale)'
      );
    }
    if (st.lampRays) {
      const rayOpacity = flash > 0.12 ? Math.min(1, (flash - 0.1) * 1.15) : 0;
      st.lampRays.setAttribute('opacity', rayOpacity.toFixed(3));
      const rayScale = 0.85 + 0.22 * flash;
      st.lampRays.setAttribute(
        'transform',
        'translate(1476 756) scale(' + rayScale.toFixed(3) + ') translate(-1476 -756)'
      );
    }

    // Plunger probe nudges right when wheel presses through the notch
    if (st.lampPlunger) {
      const nudge = activeDipRatio * 4.5;
      st.lampPlunger.setAttribute('transform', 'translate(' + nudge.toFixed(2) + ' 0)');
    }

    // Subtle mechanical impulse ripple in the flexible sensor cable right after pass
    if (st.cablePath) {
      const sag = Math.sin(tSincePass * 18) * Math.exp(-tSincePass * 5) * 3.5;
      const c1y = (786 + sag).toFixed(2);
      const c2y = (804 - sag * 0.7).toFixed(2);
      st.cablePath.setAttribute(
        'd',
        'M1486 782 C1510 ' + c1y + ', 1518 ' + c2y + ', 1546 798'
      );
    }

    // Step 2: Reveal wheel-to-wheel spacing arc cleanly along the lower-right approach to 6 o'clock
    if (st.spacingGuide) {
      const elapsedStep = Math.max(0, t - (api.stepStarted || 0));
      const targetVis = st.step >= 2 ? Math.min(1, elapsedStep / 0.45) : 0;
      const smoothVis = targetVis * targetVis * (3 - 2 * targetVis);
      st.spacingGuide.setAttribute('opacity', smoothVis.toFixed(3));

      if (smoothVis > 0.005) {
        // Arc spans the exact 45-degree spacing between the departing wheel (past 6 o'clock)
        // and the approaching wheel (before 6 o'clock), rotating smoothly with them
        const rArc = 152;
        const aDepart = SIX_OCLOCK + passPhase;
        const aApproach = aDepart - STEP_ANG;

        const x1 = st.CX + rArc * Math.cos(aApproach);
        const y1 = st.CY + rArc * Math.sin(aApproach);
        const x2 = st.CX + rArc * Math.cos(aDepart);
        const y2 = st.CY + rArc * Math.sin(aDepart);

        st.spacingArc.setAttribute(
          'd',
          'M' + x1.toFixed(1) + ' ' + y1.toFixed(1) +
          ' A' + rArc + ' ' + rArc + ' 0 0 1 ' + x2.toFixed(1) + ' ' + y2.toFixed(1)
        );
        st.spacingDotA.setAttribute('cx', x1.toFixed(1));
        st.spacingDotA.setAttribute('cy', y1.toFixed(1));
        st.spacingDotB.setAttribute('cx', x2.toFixed(1));
        st.spacingDotB.setAttribute('cy', y2.toFixed(1));
      }
    }

    // Quiet ambient movement 1: hanging inspection tag on tool cart gently sways
    if (st.cartTag) {
      const sway = Math.sin(t * 1.45) * 4.2 + Math.sin(t * 0.62 + 1.1) * 1.8;
      st.cartTag.setAttribute(
        'transform',
        'translate(154 712) rotate(' + sway.toFixed(2) + ')'
      );
    }

    // Quiet ambient movement 2: tiny oil droplet at spout tip slowly swells and settles
    if (st.oilDrop) {
      const dropPhase = (t * 0.42) % 1;
      const scale = 0.65 + 0.4 * Math.sin(dropPhase * Math.PI);
      const dropY = 1.8 * Math.sin(dropPhase * Math.PI);
      st.oilDrop.setAttribute(
        'transform',
        'translate(671 ' + (643 + dropY).toFixed(2) + ') scale(' + scale.toFixed(3) + ') translate(-671 -643)'
      );
      st.oilDrop.setAttribute('opacity', (0.55 + 0.35 * Math.sin(dropPhase * Math.PI)).toFixed(2));
    }
  },

  dispose() {
    this._state = null;
  },
});

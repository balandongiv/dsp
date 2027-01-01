Scene.register('struck-bell', {
  _els: null,
  _step: 1,
  _stepStarted: 0,
  _ghostDetails: null,

  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#' + id);

    this._step = 1;
    this._stepStarted = 0;

    this._els = {
      bellRotor: q('struck-bell-bell-rotor'),
      clapperRotor: q('struck-bell-clapper-rotor'),
      wheelRotor: q('struck-bell-wheel-rotor'),
      ropeMoving: q('struck-bell-rope-moving'),
      shadow: q('struck-bell-shadow'),
      strikeFx: q('struck-bell-strike-fx'),
      strikePlate: q('struck-bell-strike-plate'),
      strikeLeader: q('struck-bell-strike-leader'),
      strikeDot: q('struck-bell-strike-dot'),
      ghosts: q('struck-bell-ghosts'),
      ghost1: q('struck-bell-ghost-1'),
      ghost2: q('struck-bell-ghost-2'),
      ghost3: q('struck-bell-ghost-3'),
      labelFading: q('struck-bell-label-fading'),
      pigeon1: q('struck-bell-pigeon-1'),
      pigeon1Wing: q('struck-bell-pigeon-1-wing'),
      pigeon2: q('struck-bell-pigeon-2'),
      pigeon2Wing: q('struck-bell-pigeon-2-wing'),
      cloud1: q('struck-bell-cloud-1'),
      cloud2: q('struck-bell-cloud-2'),
      cloud3: q('struck-bell-cloud-3'),
      vane: q('struck-bell-vane'),
      puff1: q('struck-bell-puff-1'),
      puff2: q('struck-bell-puff-2'),
      puff3: q('struck-bell-puff-3'),
    };

    // Add fine cast rivet dots along bell shoulder band once in setup
    const bellRotor = this._els.bellRotor;
    if (bellRotor && !root.querySelector('#struck-bell-extra-beads')) {
      const ns = 'http://www.w3.org/2000/svg';
      const beads = document.createElementNS(ns, 'g');
      beads.setAttribute('id', 'struck-bell-extra-beads');
      for (let i = -5; i <= 5; i += 1) {
        const dot = document.createElementNS(ns, 'circle');
        const bx = i * 11;
        const by = 66 + (bx * bx) * 0.0014;
        dot.setAttribute('cx', bx.toFixed(1));
        dot.setAttribute('cy', by.toFixed(1));
        dot.setAttribute('r', '2.1');
        dot.setAttribute('fill', 'var(--sk-blue-line)');
        beads.appendChild(dot);
      }
      bellRotor.appendChild(beads);
    }

    // Add subtle wood-grain pegs on the axle beam once in setup
    const headstock = q('struck-bell-headstock');
    if (headstock && !root.querySelector('#struck-bell-yoke-pegs')) {
      const ns = 'http://www.w3.org/2000/svg';
      const pegs = document.createElementNS(ns, 'g');
      pegs.setAttribute('id', 'struck-bell-yoke-pegs');
      const coords = [
        [-84, -8],
        [-78, 9],
        [84, -8],
        [78, 9],
      ];
      for (let i = 0; i < coords.length; i += 1) {
        const c = document.createElementNS(ns, 'circle');
        c.setAttribute('cx', String(coords[i][0]));
        c.setAttribute('cy', String(coords[i][1]));
        c.setAttribute('r', '2.8');
        c.setAttribute('fill', 'var(--sk-blue-line)');
        c.setAttribute('stroke', 'var(--sk-navy)');
        c.setAttribute('stroke-width', '1.4');
        pegs.appendChild(c);
      }
      headstock.appendChild(pegs);
    }
  },

  step(n, api) {
    this._step = Math.max(1, n | 0);
    this._stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
  },

  draw(api, t) {
    const els = this._els;
    if (!els || !els.bellRotor) return;

    const clamp01 = (v) => (v < 0 ? 0 : (v > 1 ? 1 : v));
    const smoothstep = (e0, e1, x) => {
      const u = clamp01((x - e0) / (e1 - e0));
      return u * u * (3 - 2 * u);
    };

    // Shared continuous 6.8 s strike-and-ring-down cycle (no reset on step change)
    // Start at phase offset 0.56 s so students see the wind-up and strike quickly.
    const PERIOD = 6.8;
    const T_WIND_START = 0.44;
    const T_WIND_PEAK = 0.90;
    const T_STRIKE = 1.12;
    const u = ((t + 0.56) % PERIOD + PERIOD) % PERIOD;
    const s = u - T_STRIKE; // seconds since strike (negative before strike)

    let bellDeg = 0;
    let clapperDeg = 0;
    let strikeIntensity = 0;
    let strikeRing = 0;
    let microBuzz = 0;

    if (u < T_WIND_START) {
      // Quiet rest after fading tail: gentle residual sway settling smoothly to zero
      const restFade = 1 - smoothstep(0.0, T_WIND_START, u);
      bellDeg = Math.sin(u * 5.2) * 0.45 * restFade;
      clapperDeg = -bellDeg * 0.85;
    } else if (u < T_WIND_PEAK) {
      // Smooth wind-up right before strike
      const w = smoothstep(T_WIND_START, T_WIND_PEAK, u);
      clapperDeg = -17.5 * w;
      bellDeg = 0.7 * w;
    } else if (u < T_STRIKE) {
      // Accelerating sweep left to exact inner left sound-bow contact (+24.0 deg)
      const a = (u - T_WIND_PEAK) / (T_STRIKE - T_WIND_PEAK);
      const accel = a * a;
      clapperDeg = -17.5 + (24.0 + 17.5) * accel;
      bellDeg = 0.7 * (1 - accel);
    } else {
      // Struck! Instantaneous angular speed starts fast & wide, then gently slows & fades.
      // Frequency eases from omega0 = 7.8 rad/s to omegaInf = 5.2 rad/s (smooth C-infinity).
      const omegaInf = 5.2;
      const dOmega = 2.6;
      const kappa = 0.45;
      const gamma = 0.47;
      const phi = omegaInf * s + (dOmega / kappa) * (1 - Math.exp(-kappa * s));

      // Smooth fade-out tail envelope near end of cycle so loop is seamless
      const tailEnv = 1 - smoothstep(4.75, PERIOD - T_STRIKE - 0.08, s);
      const amp = 20.2 * Math.exp(-gamma * s) * tailEnv;
      bellDeg = amp * Math.sin(phi);

      // High-frequency bronze wall micro-shimmer immediately after strike
      if (s < 0.34) {
        microBuzz = Math.exp(-s * 11.5) * Math.sin(s * 68.0) * 1.15;
      }

      // Clapper rebounds from exact contact (+24 deg), settles naturally inside cavity
      const clapFree = 24.0 * Math.exp(-1.35 * s) * Math.cos(6.1 * s);
      const gravPlumb = -bellDeg * 0.72;
      const blend = smoothstep(0.0, 2.2, s);
      const rawClap = clapFree * (1 - blend) + gravPlumb * blend;
      // Strictly clamp so clapper ball never penetrates inner left/right sound bow
      clapperDeg = Math.max(-21.5, Math.min(23.6, rawClap));

      // Orange strike burst + label flash right after contact
      strikeIntensity = Math.exp(-s * 4.8) * (1 - smoothstep(0.45, 0.95, s));
      strikeRing = (1 - smoothstep(0.0, 0.62, s));
    }

    const totalBellDeg = bellDeg + microBuzz;
    const bellRad = (totalBellDeg * Math.PI) / 180;

    // 1. Bell & Clapper rotation
    els.bellRotor.setAttribute('transform', 'rotate(' + totalBellDeg.toFixed(2) + ')');
    if (els.clapperRotor) {
      els.clapperRotor.setAttribute(
        'transform',
        'translate(0 62) rotate(' + clapperDeg.toFixed(2) + ')'
      );
    }

    // 2. Coupled spoked wheel rotation & hanging rope vertical travel
    if (els.wheelRotor) {
      els.wheelRotor.setAttribute('transform', 'rotate(' + (totalBellDeg * 1.0).toFixed(2) + ')');
    }
    if (els.ropeMoving) {
      const ropeDy = 104 * bellRad;
      els.ropeMoving.setAttribute('transform', 'translate(0 ' + ropeDy.toFixed(2) + ')');
    }

    // 3. Soft floor shadow tracking bell swing
    if (els.shadow) {
      const sx = 1315 - 122 * Math.sin(bellRad);
      const srx = 148 + 18 * Math.abs(Math.sin(bellRad));
      els.shadow.setAttribute('cx', sx.toFixed(1));
      els.shadow.setAttribute('rx', srx.toFixed(1));
    }

    // 4. Orange Strike burst anchored inside bell at contact point (-91, 219)
    if (els.strikeFx) {
      if (strikeIntensity > 0.01) {
        const sc = 0.72 + (1 - strikeRing) * 0.56;
        els.strikeFx.setAttribute('opacity', Math.min(1, strikeIntensity * 1.25).toFixed(3));
        els.strikeFx.setAttribute(
          'transform',
          'translate(-91 219) scale(' + sc.toFixed(3) + ')'
        );
      } else {
        els.strikeFx.setAttribute('opacity', '0');
      }
    }

    // 5. Strike label plate highlight + leader line locked to outer left sound bow (-116, 219)
    const wx = 1315 + (-116) * Math.cos(bellRad) - 219 * Math.sin(bellRad);
    const wy = 400 + (-116) * Math.sin(bellRad) + 219 * Math.cos(bellRad);
    const lx = wx - 16;
    const ly = wy + 2;

    if (els.strikeLeader) {
      els.strikeLeader.setAttribute('x2', lx.toFixed(1));
      els.strikeLeader.setAttribute('y2', ly.toFixed(1));
    }
    if (els.strikeDot) {
      els.strikeDot.setAttribute('cx', lx.toFixed(1));
      els.strikeDot.setAttribute('cy', ly.toFixed(1));
    }
    const strikeHot = s >= 0 && s < 1.15;
    if (els.strikePlate) {
      els.strikePlate.setAttribute(
        'fill',
        strikeHot ? 'var(--sk-accent-soft)' : 'var(--sk-card)'
      );
      els.strikePlate.setAttribute(
        'stroke',
        strikeHot ? 'var(--sk-accent)' : 'var(--sk-pale-border)'
      );
      els.strikePlate.setAttribute('stroke-width', strikeHot ? '4' : '3.2');
    }
    if (els.strikeLeader) {
      els.strikeLeader.setAttribute(
        'stroke',
        strikeHot ? 'var(--sk-accent)' : 'var(--sk-pale-border)'
      );
    }
    if (els.strikeDot) {
      els.strikeDot.setAttribute(
        'fill',
        strikeHot ? 'var(--sk-accent)' : 'var(--sk-card)'
      );
      els.strikeDot.setAttribute(
        'stroke',
        strikeHot ? 'var(--sk-accent)' : 'var(--sk-pale-border)'
      );
    }

    // 6. Step 2 elements: strictly invisible before Step 2, smooth fade-in on Step 2
    const stepStarted = (api && typeof api.stepStarted === 'number') ? api.stepStarted : this._stepStarted;
    const reveal = this._step >= 2 ? smoothstep(0.0, 0.52, t - stepStarted) : 0;

    if (els.ghosts) {
      els.ghosts.setAttribute('opacity', reveal.toFixed(3));
    }
    if (els.labelFading) {
      els.labelFading.setAttribute('opacity', reveal.toFixed(3));
    }

    // Subtle peak highlight on each ghost rim as the bell passes its fading turning points
    if (reveal > 0.01) {
      const pulse = (targetDeg) => {
        const d = Math.abs(bellDeg - targetDeg);
        const hit = (s > 0.1) ? Math.max(0, 1 - d / 2.2) : 0;
        return 0.42 + 0.58 * hit;
      };
      if (els.ghost1) els.ghost1.setAttribute('opacity', pulse(-15.0).toFixed(3));
      if (els.ghost2) els.ghost2.setAttribute('opacity', pulse(-9.8).toFixed(3));
      if (els.ghost3) els.ghost3.setAttribute('opacity', pulse(-6.1).toFixed(3));
    }

    // 7. Two pigeons: quiet breathing/shifting + startled wing-lift & mini hop on strike
    const p1Breath = Math.sin(t * 2.5) * 1.1;
    const p2Breath = Math.sin(t * 2.1 + 1.4) * 1.2;

    let p1Lift = 0;
    let p1Hop = 0;
    let p2Lift = 0;
    let p2Hop = 0;

    if (s >= 0.0 && s < 1.55) {
      // Pigeon 1 reacts briskly at strike
      const r1 = smoothstep(0.0, 0.09, s) * (1 - smoothstep(0.28, 1.32, s));
      const flap1 = Math.sin(s * 24.0) * 11 * Math.exp(-s * 2.4);
      p1Lift = -58 * r1 + flap1 * smoothstep(0.04, 0.18, s);
      p1Hop = -7.5 * Math.sin(Math.PI * clamp01(s / 0.32));

      // Pigeon 2 reacts 0.06 s later with its own rhythm
      const s2 = s - 0.06;
      if (s2 > 0) {
        const r2 = smoothstep(0.0, 0.10, s2) * (1 - smoothstep(0.32, 1.45, s2));
        const flap2 = Math.sin(s2 * 21.0 + 0.5) * 13 * Math.exp(-s2 * 2.2);
        p2Lift = -66 * r2 + flap2 * smoothstep(0.05, 0.20, s2);
        p2Hop = -9.0 * Math.sin(Math.PI * clamp01(s2 / 0.36));
      }
    }

    // Calm resting micro-flutter on wings even after settling
    const idleW1 = Math.sin(t * 1.8) * 2.8;
    const idleW2 = Math.sin(t * 1.5 + 2.1) * 3.1;

    if (els.pigeon1) {
      els.pigeon1.setAttribute(
        'transform',
        'translate(966 ' + (382 + p1Hop).toFixed(2) + ') scale(1 ' + (1 + p1Breath * 0.015).toFixed(3) + ')'
      );
    }
    if (els.pigeon1Wing) {
      els.pigeon1Wing.setAttribute(
        'transform',
        'translate(4 -24) rotate(' + (p1Lift + idleW1).toFixed(2) + ')'
      );
    }
    if (els.pigeon2) {
      els.pigeon2.setAttribute(
        'transform',
        'translate(1042 ' + (382 + p2Hop).toFixed(2) + ') scale(1 ' + (1 + p2Breath * 0.015).toFixed(3) + ')'
      );
    }
    if (els.pigeon2Wing) {
      els.pigeon2Wing.setAttribute(
        'transform',
        'translate(4 -25) rotate(' + (p2Lift + idleW2).toFixed(2) + ')'
      );
    }

    // 8. Quiet background life: drifting flat clouds, town weather vane, chimney smoke
    if (els.cloud1) {
      const c1x = 850 + ((t * 7.5 + 88) % 280);
      els.cloud1.setAttribute('transform', 'translate(' + c1x.toFixed(1) + ' 342)');
    }
    if (els.cloud2) {
      const c2x = 1090 + ((t * 5.2 + 150) % 460);
      els.cloud2.setAttribute('transform', 'translate(' + c2x.toFixed(1) + ' 356)');
    }
    if (els.cloud3) {
      const c3x = 1520 + ((t * 6.4 + 130) % 290);
      els.cloud3.setAttribute('transform', 'translate(' + c3x.toFixed(1) + ' 364)');
    }
    if (els.vane) {
      const vDeg = Math.sin(t * 0.9) * 8 + Math.sin(t * 2.3) * 3;
      els.vane.setAttribute('transform', 'translate(960 488) scale(' + (0.88 + 0.12 * Math.cos(vDeg * 0.08)).toFixed(3) + ' 1)');
    }

    // Chimney smoke puffs rising continuously on right town skyline
    const updatePuff = (el, phase) => {
      if (!el) return;
      const p = ((t * 0.28 + phase) % 1 + 1) % 1;
      const px = 1610 + p * 36 + Math.sin(t * 1.4 + phase * 6) * 4;
      const py = 546 - p * 68;
      const pr = 4.5 + p * 8.5;
      const po = (p < 0.2 ? p / 0.2 : 1 - (p - 0.2) / 0.8) * 0.85;
      el.setAttribute('cx', px.toFixed(1));
      el.setAttribute('cy', py.toFixed(1));
      el.setAttribute('r', pr.toFixed(1));
      el.setAttribute('opacity', po.toFixed(3));
    };
    updatePuff(els.puff1, 0.0);
    updatePuff(els.puff2, 0.33);
    updatePuff(els.puff3, 0.67);
  },

  dispose() {
    this._els = null;
  },
});

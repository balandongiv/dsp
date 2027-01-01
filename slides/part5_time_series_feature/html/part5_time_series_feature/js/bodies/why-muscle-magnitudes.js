Scene.register('why-muscle-magnitudes', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const P = 'why-muscle-magnitudes-';
    const q = (id) => root.querySelector('#' + P + id);

    const parsePivot = (el, fx, fy) => {
      if (el && el.dataset && el.dataset.pivot) {
        const parts = el.dataset.pivot.split(',');
        const x = parseFloat(parts[0]);
        const y = parseFloat(parts[1]);
        if (Number.isFinite(x) && Number.isFinite(y)) return { x, y };
      }
      return { x: fx, y: fy };
    };

    const getCenter = (el, fx, fy) => {
      if (el && typeof el.getBBox === 'function') {
        try {
          const b = el.getBBox();
          if (b && (b.width > 0 || b.height > 0)) {
            return { x: b.x + b.width * 0.5, y: b.y + b.height * 0.5 };
          }
        } catch (e) {}
      }
      return { x: fx, y: fy };
    };

    const s = {
      step: 1,
      curFlex: 0.08,
      fromFlex: 0.08,
      lastStepChangeT: 0,
      hasDrawn: false,

      traysShadow: q('trays-shadow'),
      cablePath: q('cable-path'),
      cablePulsesGroup: q('cable-pulses'),
      cableLen: 0,
      cablePulses: [],

      recLed: q('rec-led'),
      recDial: q('rec-dial'),
      windowBand: q('window-band'),
      emgTrace: q('emg-trace'),
      cursor: q('cursor'),

      inputsGroup: q('inputs-group'),
      strip1: q('strip-1'),
      strip2: q('strip-2'),
      flyStrip1: q('fly-strip-1'),
      flyStrip2: q('fly-strip-2'),

      elecDot1: q('elec-dot-1'),
      elecDot2: q('elec-dot-2'),

      gears: {
        drum: { el: q('gear-drum'), p: null },
        mid: { el: q('gear-mid'), p: null },
        drive: { el: q('gear-drive'), p: null },
      },

      fingers: [
        {
          name: 'index',
          lag: 0.0,
          base: { el: q('finger-index'), p: null, open: 3, close: -22 },
          mid: { el: q('finger-index-mid'), p: null, open: 2, close: -28 },
          tip: { el: q('finger-index-tip'), p: null, open: 1, close: -26 },
        },
        {
          name: 'middle',
          lag: 0.05,
          base: { el: q('finger-middle'), p: null, open: 2, close: -24 },
          mid: { el: q('finger-middle-mid'), p: null, open: 2, close: -30 },
          tip: { el: q('finger-middle-tip'), p: null, open: 1, close: -28 },
        },
        {
          name: 'ring',
          lag: 0.1,
          base: { el: q('finger-ring'), p: null, open: 2, close: -22 },
          mid: { el: q('finger-ring-mid'), p: null, open: 1, close: -28 },
          tip: { el: q('finger-ring-tip'), p: null, open: 1, close: -26 },
        },
        {
          name: 'pinky',
          lag: 0.15,
          base: { el: q('finger-pinky'), p: null, open: 2, close: -18 },
          mid: { el: q('finger-pinky-mid'), p: null, open: 1, close: -24 },
          tip: { el: q('finger-pinky-tip'), p: null, open: 1, close: -22 },
        },
      ],

      thumb: {
        lag: 0.24,
        base: { el: q('finger-thumb'), p: null, open: -4, close: 24 },
        tip: { el: q('finger-thumb-tip'), p: null, open: -3, close: 22 },
      },

      pulleys: [],
      tendonMarkersGroup: q('tendon-markers'),
      tendonItems: [],
      centers: {},
    };

    // Parse pivots for fingers & thumb
    const fingerFallbacks = {
      index: [[1284, 488], [1192, 434], [1116, 392]],
      middle: [[1278, 542], [1174, 504], [1088, 476]],
      ring: [[1280, 596], [1184, 578], [1106, 566]],
      pinky: [[1290, 648], [1214, 646], [1152, 648]],
    };
    for (let i = 0; i < s.fingers.length; i++) {
      const f = s.fingers[i];
      const fb = fingerFallbacks[f.name];
      f.base.p = parsePivot(f.base.el, fb[0][0], fb[0][1]);
      f.mid.p = parsePivot(f.mid.el, fb[1][0], fb[1][1]);
      f.tip.p = parsePivot(f.tip.el, fb[2][0], fb[2][1]);
    }
    s.thumb.base.p = parsePivot(s.thumb.base.el, 1350, 740);
    s.thumb.tip.p = parsePivot(s.thumb.tip.el, 1262, 774);

    // Parse pivots for gears
    s.gears.drum.p = parsePivot(s.gears.drum.el, 1364, 672);
    s.gears.mid.p = parsePivot(s.gears.mid.el, 1368, 594);
    s.gears.drive.p = parsePivot(s.gears.drive.el, 1418, 622);

    // Guide pulleys
    const pulleyFallbacks = [
      [1322, 504, 0.0],
      [1318, 552, 0.05],
      [1318, 602, 0.1],
      [1322, 652, 0.15],
      [1366, 726, 0.24],
    ];
    for (let i = 0; i < 5; i++) {
      const el = q('pulley-' + (i + 1));
      const fb = pulleyFallbacks[i];
      s.pulleys.push({
        el,
        p: getCenter(el, fb[0], fb[1]),
        lag: fb[2],
        dir: i === 4 ? -1 : 1,
      });
    }

    // Measure centers for strip transfer animations
    s.centers.win = getCenter(s.windowBand, 378, 725);
    s.centers.strip1 = getCenter(s.strip1, 792, 676);
    s.centers.strip2 = getCenter(s.strip2, 792, 756);
    s.centers.fly1 = getCenter(s.flyStrip1, s.centers.strip1.x, s.centers.strip1.y);
    s.centers.fly2 = getCenter(s.flyStrip2, s.centers.strip2.x, s.centers.strip2.y);

    // Build tendon bead markers along each tendon path
    const tendonDefs = [
      { id: 'tendon-index', lag: 0.0, accent: true },
      { id: 'tendon-middle', lag: 0.05, accent: false },
      { id: 'tendon-ring', lag: 0.1, accent: false },
      { id: 'tendon-pinky', lag: 0.15, accent: false },
      { id: 'tendon-thumb', lag: 0.24, accent: true },
    ];
    if (s.tendonMarkersGroup) {
      while (s.tendonMarkersGroup.firstChild) {
        s.tendonMarkersGroup.removeChild(s.tendonMarkersGroup.firstChild);
      }
      for (let i = 0; i < tendonDefs.length; i++) {
        const def = tendonDefs[i];
        const pathEl = q(def.id);
        if (!pathEl || typeof pathEl.getTotalLength !== 'function') continue;
        const len = pathEl.getTotalLength();
        const dot = document.createElementNS(NS, 'circle');
        dot.setAttribute('r', '3.6');
        dot.setAttribute('fill', def.accent ? 'var(--sk-accent-soft)' : 'var(--sk-card)');
        dot.setAttribute('stroke', def.accent ? 'var(--sk-accent)' : 'var(--sk-navy)');
        dot.setAttribute('stroke-width', '2');
        s.tendonMarkersGroup.appendChild(dot);
        s.tendonItems.push({ pathEl, len, dot, lag: def.lag });
      }
    }

    // Build continuous EMG signal pulses flowing along the forearm-to-recorder cable
    if (s.cablePath && s.cablePulsesGroup && typeof s.cablePath.getTotalLength === 'function') {
      s.cableLen = s.cablePath.getTotalLength();
      while (s.cablePulsesGroup.firstChild) {
        s.cablePulsesGroup.removeChild(s.cablePulsesGroup.firstChild);
      }
      const pulseCount = 6;
      for (let i = 0; i < pulseCount; i++) {
        const c = document.createElementNS(NS, 'circle');
        c.setAttribute('r', '4.2');
        c.setAttribute('fill', 'var(--sk-accent)');
        c.setAttribute('stroke', 'var(--sk-card)');
        c.setAttribute('stroke-width', '1.6');
        s.cablePulsesGroup.appendChild(c);
        s.cablePulses.push(c);
      }
    }

    this._s = s;
  },

  step(n, api) {
    const s = this._s;
    if (!s) return;
    const prevStep = s.step;
    s.step = n;
    if (s.hasDrawn && prevStep !== n) {
      s.fromFlex = s.curFlex;
    } else {
      s.fromFlex = n === 2 ? 0.92 : 0.08;
    }
    s.lastStepChangeT = api && Number.isFinite(api.stepStarted) ? api.stepStarted : 0;
  },

  draw(api, t) {
    const s = this._s;
    if (!s) return;

    const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
    const smoothstep = (x) => {
      const u = clamp(x, 0, 1);
      return u * u * (3 - 2 * u);
    };
    const easeOutCubic = (x) => {
      const u = clamp(x, 0, 1);
      return 1 - (1 - u) * (1 - u) * (1 - u);
    };
    const lerp = (a, b, u) => a + (b - a) * u;

    const step = s.step;
    const stepStarted = Number.isFinite(api.stepStarted) ? api.stepStarted : s.lastStepChangeT;
    const dtStep = Math.max(0, t - stepStarted);

    // 1. Hand flexion envelope as a smooth function of (step, t)
    // Step 1: flexes closed as recorder runs through 200 ms interval, then gentle open-close demo
    // Step 2: extends open while cursor sweeps onward, then gentle demo
    // Step 3: closes again as another trace segment moves past, then continuous gentle demo
    const demoCycle = (elapsed, startClosed) => {
      const period = 6.4;
      const phase = (elapsed / period) * Math.PI * 2;
      const wave = startClosed ? Math.cos(phase) : -Math.cos(phase);
      return 0.5 + 0.42 * wave;
    };

    const flexAtTime = (targetStep, localDt) => {
      const breathe = 0.015 * Math.sin(t * 1.45);
      if (targetStep === 1) {
        if (localDt < 2.2) {
          return lerp(0.08, 0.92, smoothstep(localDt / 2.2)) + breathe;
        }
        if (localDt < 3.4) {
          return 0.92 + breathe;
        }
        return clamp(demoCycle(localDt - 3.4, true) + breathe, 0.04, 0.96);
      }
      if (targetStep === 2) {
        if (localDt < 2.0) {
          return lerp(0.92, 0.08, smoothstep(localDt / 2.0)) + breathe;
        }
        if (localDt < 3.2) {
          return 0.08 + breathe;
        }
        return clamp(demoCycle(localDt - 3.2, false) + breathe, 0.04, 0.96);
      }
      // Step 3+
      if (localDt < 2.2) {
        return lerp(0.08, 0.92, smoothstep(localDt / 2.2)) + breathe;
      }
      if (localDt < 3.0) {
        return 0.92 + breathe;
      }
      return clamp(demoCycle(localDt - 3.0, true) + breathe, 0.04, 0.96);
    };

    const rawTarget = flexAtTime(step, dtStep);
    const blendIn = smoothstep(dtStep / 0.55);
    const mainFlex = lerp(s.fromFlex, rawTarget, blendIn);
    s.curFlex = mainFlex;
    s.hasDrawn = true;

    // Helper for slight per-digit phase lag (thumb moves slightly later)
    const digitFlex = (lag) => {
      const delayedDt = Math.max(0, dtStep - lag * 1.35);
      const delayedTarget = flexAtTime(step, delayedDt);
      const b = smoothstep(dtStep / (0.55 + lag));
      return clamp(lerp(s.fromFlex, delayedTarget, b), 0, 1);
    };

    // 2. Animate five jointed fingers (four fingers + delayed thumb)
    for (let i = 0; i < s.fingers.length; i++) {
      const f = s.fingers[i];
      const df = digitFlex(f.lag);
      const aBase = lerp(f.base.open, f.base.close, df);
      const aMid = lerp(f.mid.open, f.mid.close, df);
      const aTip = lerp(f.tip.open, f.tip.close, df);
      if (f.base.el) {
        f.base.el.setAttribute('transform', 'rotate(' + aBase.toFixed(2) + ' ' + f.base.p.x + ' ' + f.base.p.y + ')');
      }
      if (f.mid.el) {
        f.mid.el.setAttribute('transform', 'rotate(' + aMid.toFixed(2) + ' ' + f.mid.p.x + ' ' + f.mid.p.y + ')');
      }
      if (f.tip.el) {
        f.tip.el.setAttribute('transform', 'rotate(' + aTip.toFixed(2) + ' ' + f.tip.p.x + ' ' + f.tip.p.y + ')');
      }
    }

    const tf = digitFlex(s.thumb.lag);
    if (s.thumb.base.el) {
      const aTB = lerp(s.thumb.base.open, s.thumb.base.close, tf);
      s.thumb.base.el.setAttribute(
        'transform',
        'rotate(' + aTB.toFixed(2) + ' ' + s.thumb.base.p.x + ' ' + s.thumb.base.p.y + ')'
      );
    }
    if (s.thumb.tip.el) {
      const aTT = lerp(s.thumb.tip.open, s.thumb.tip.close, tf);
      s.thumb.tip.el.setAttribute(
        'transform',
        'rotate(' + aTT.toFixed(2) + ' ' + s.thumb.tip.p.x + ' ' + s.thumb.tip.p.y + ')'
      );
    }

    // 3. Meshed gear train coupled directly to hand flexion
    const drumDeg = mainFlex * 92;
    const midDeg = -drumDeg * 1.45;
    const driveDeg = drumDeg * 3.1;

    if (s.gears.drum.el) {
      s.gears.drum.el.setAttribute(
        'transform',
        'rotate(' + drumDeg.toFixed(2) + ' ' + s.gears.drum.p.x + ' ' + s.gears.drum.p.y + ')'
      );
    }
    if (s.gears.mid.el) {
      s.gears.mid.el.setAttribute(
        'transform',
        'rotate(' + midDeg.toFixed(2) + ' ' + s.gears.mid.p.x + ' ' + s.gears.mid.p.y + ')'
      );
    }
    if (s.gears.drive.el) {
      s.gears.drive.el.setAttribute(
        'transform',
        'rotate(' + driveDeg.toFixed(2) + ' ' + s.gears.drive.p.x + ' ' + s.gears.drive.p.y + ')'
      );
    }

    // 4. Guide pulleys & tendon crimp markers moving with tendon pull
    for (let i = 0; i < s.pulleys.length; i++) {
      const pul = s.pulleys[i];
      if (!pul.el) continue;
      const pf = digitFlex(pul.lag);
      const pDeg = pf * 135 * pul.dir;
      pul.el.setAttribute('transform', 'rotate(' + pDeg.toFixed(2) + ' ' + pul.p.x + ' ' + pul.p.y + ')');
    }

    for (let i = 0; i < s.tendonItems.length; i++) {
      const item = s.tendonItems[i];
      const pf = digitFlex(item.lag);
      // Tendon paths go from capstan drum (0) toward finger knuckle (len);
      // pulling in during flexion shifts the marker closer to the capstan drum.
      const frac = lerp(0.58, 0.24, pf);
      const pt = item.pathEl.getPointAtLength(item.len * frac);
      item.dot.setAttribute('cx', pt.x.toFixed(1));
      item.dot.setAttribute('cy', pt.y.toFixed(1));
    }

    // 5. Quiet continuous movement: electrodes & EMG pulses flowing down cable to recorder
    const activity = 0.35 + 0.65 * mainFlex;
    const ePulse1 = 0.5 + 0.5 * Math.sin(t * 5.2);
    const ePulse2 = 0.5 + 0.5 * Math.sin(t * 5.2 + 1.1);
    if (s.elecDot1) {
      s.elecDot1.setAttribute('r', (5.4 + 1.4 * activity * ePulse1).toFixed(2));
      s.elecDot1.setAttribute('opacity', (0.65 + 0.35 * ePulse1).toFixed(2));
    }
    if (s.elecDot2) {
      s.elecDot2.setAttribute('r', (5.4 + 1.4 * activity * ePulse2).toFixed(2));
      s.elecDot2.setAttribute('opacity', (0.65 + 0.35 * ePulse2).toFixed(2));
    }

    if (s.cableLen > 0 && s.cablePulses.length > 0) {
      const speed = 0.22; // full cable traversals per second
      const n = s.cablePulses.length;
      for (let i = 0; i < n; i++) {
        const u = (t * speed + i / n) % 1;
        const pt = s.cablePath.getPointAtLength(u * s.cableLen);
        const edgeFade = Math.min(1, u * 10, (1 - u) * 10);
        const op = edgeFade * (0.48 + 0.52 * activity);
        s.cablePulses[i].setAttribute('transform', 'translate(' + pt.x.toFixed(1) + ' ' + pt.y.toFixed(1) + ')');
        s.cablePulses[i].setAttribute('opacity', op.toFixed(2));
      }
    }

    // Recorder status LED gentle rhythm
    if (s.recLed) {
      const ledOp = 0.55 + 0.45 * (0.5 + 0.5 * Math.sin(t * 4.0));
      s.recLed.setAttribute('opacity', ledOp.toFixed(2));
    }

    // 6. Unscaled scrolling EMG trace inside recorder screen (x: 180..596, y center: 725)
    if (s.emgTrace) {
      const xStart = 180;
      const xEnd = 596;
      const dx = 6;
      const scroll = t * 66;
      let d = '';
      for (let x = xStart; x <= xEnd; x += dx) {
        const p = x + scroll;
        // Alternating muscle-activity burst envelope + interference-like unscaled EMG spikes
        const burstWave = 0.5 + 0.5 * Math.sin(p * 0.0155 - 1.1);
        const env = 0.16 + 0.84 * Math.pow(burstWave, 2.1);
        const raw =
          0.44 * Math.sin(p * 0.43) +
          0.31 * Math.sin(p * 0.79 + 1.3) +
          0.19 * Math.sin(p * 1.27 + 2.4) +
          0.14 * Math.cos(p * 1.91 + 0.7);
        const y = 725 + raw * env * 44;
        d += (x === xStart ? 'M' : 'L') + x + ' ' + y.toFixed(1);
      }
      s.emgTrace.setAttribute('d', d);
    }

    // 7. Continuous rightward sweeping cursor across the recorder screen (x: 180..596)
    const sweepPeriod = 6.4;
    const sweepPhase = (t / sweepPeriod + 0.22) % 1;
    const cursorX = 180 + sweepPhase * 416;
    const inWindow = cursorX >= 304 && cursorX <= 452;

    if (s.cursor) {
      const edgeOp = Math.min(1, sweepPhase * 18, (1 - sweepPhase) * 18);
      s.cursor.setAttribute('transform', 'translate(' + cursorX.toFixed(1) + ' 0)');
      s.cursor.setAttribute('opacity', edgeOp.toFixed(2));
    }
    if (s.windowBand) {
      const winOp = inWindow ? 0.95 : 0.62;
      s.windowBand.setAttribute('opacity', winOp.toFixed(2));
    }

    // 8. Two plain 'Inputs' trays & strip transfer (strictly hidden before step 2)
    if (step < 2) {
      if (s.inputsGroup) {
        s.inputsGroup.setAttribute('visibility', 'hidden');
        s.inputsGroup.setAttribute('opacity', '0');
      }
      if (s.traysShadow) {
        s.traysShadow.setAttribute('opacity', '0');
      }
      if (s.flyStrip1) s.flyStrip1.setAttribute('opacity', '0');
      if (s.flyStrip2) s.flyStrip2.setAttribute('opacity', '0');
      return;
    }

    // Step 2 and Step 3: show trays and animate flying strips from the 200 ms bracket
    if (s.inputsGroup) {
      s.inputsGroup.setAttribute('visibility', 'visible');
      const groupOp = step === 2 ? easeOutCubic(dtStep / 0.45) : 1;
      s.inputsGroup.setAttribute('opacity', groupOp.toFixed(2));
      if (s.traysShadow) {
        s.traysShadow.setAttribute('opacity', groupOp.toFixed(2));
      }
    }

    const animateFlyStrip = (el, flyCenter, targetCenter, progress, arcY) => {
      if (!el) return;
      if (progress <= 0 || progress >= 1) {
        el.setAttribute('opacity', '0');
        return;
      }
      const u = smoothstep(progress);
      const cx = lerp(s.centers.win.x, targetCenter.x, u);
      const cy = lerp(s.centers.win.y, targetCenter.y, u) + Math.sin(Math.PI * u) * arcY;
      const tx = cx - flyCenter.x;
      const ty = cy - flyCenter.y;
      const op = Math.pow(Math.sin(Math.PI * clamp(progress, 0, 1)), 0.35);
      el.setAttribute('transform', 'translate(' + tx.toFixed(1) + ' ' + ty.toFixed(1) + ')');
      el.setAttribute('opacity', op.toFixed(2));
    };

    if (step === 2) {
      // Initial transfer on step 2 entry, then gentle repeat each time cursor exits 200 ms window
      const p1Init = (dtStep - 0.3) / 1.05;
      const p2Init = (dtStep - 0.44) / 1.05;

      // After initial arrival, also launch a subtle refresh strip when cursor exits x = 452 (phase ~ 0.654)
      const afterInit = dtStep > 1.8;
      const postExit = (sweepPhase - 0.654 + 1) % 1;
      const repeatActive = afterInit && postExit < 0.22;
      const p1 = repeatActive ? postExit / 0.18 : p1Init;
      const p2 = repeatActive ? (postExit - 0.03) / 0.18 : p2Init;

      animateFlyStrip(s.flyStrip1, s.centers.fly1, s.centers.strip1, p1, -24);
      animateFlyStrip(s.flyStrip2, s.centers.fly2, s.centers.strip2, p2, 22);

      if (s.strip1) {
        const s1Op = dtStep > 1.5 ? 1 : smoothstep((p1Init - 0.72) / 0.28);
        s.strip1.setAttribute('opacity', s1Op.toFixed(2));
      }
      if (s.strip2) {
        const s2Op = dtStep > 1.65 ? 1 : smoothstep((p2Init - 0.72) / 0.28);
        s.strip2.setAttribute('opacity', s2Op.toFixed(2));
      }
    } else {
      // Step 3: trays already hold strips; send another pair on entry and each window pass
      const p1Init = (dtStep - 0.25) / 1.0;
      const p2Init = (dtStep - 0.4) / 1.0;
      const afterInit = dtStep > 1.7;
      const postExit = (sweepPhase - 0.654 + 1) % 1;
      const repeatActive = afterInit && postExit < 0.22;
      const p1 = repeatActive ? postExit / 0.18 : p1Init;
      const p2 = repeatActive ? (postExit - 0.03) / 0.18 : p2Init;

      animateFlyStrip(s.flyStrip1, s.centers.fly1, s.centers.strip1, p1, -24);
      animateFlyStrip(s.flyStrip2, s.centers.fly2, s.centers.strip2, p2, 22);

      // Gentle highlight pulse in the trays as each new segment arrives
      const arrive1 = p1 > 0.75 && p1 < 1.05 ? 0.18 * Math.sin(((p1 - 0.75) / 0.3) * Math.PI) : 0;
      const arrive2 = p2 > 0.75 && p2 < 1.05 ? 0.18 * Math.sin(((p2 - 0.75) / 0.3) * Math.PI) : 0;
      if (s.strip1) s.strip1.setAttribute('opacity', (0.82 + arrive1).toFixed(2));
      if (s.strip2) s.strip2.setAttribute('opacity', (0.82 + arrive2).toFixed(2));
    }
  },

  dispose() {
    const s = this._s;
    if (!s) return;
    if (s.cablePulsesGroup) {
      while (s.cablePulsesGroup.firstChild) {
        s.cablePulsesGroup.removeChild(s.cablePulsesGroup.firstChild);
      }
    }
    if (s.tendonMarkersGroup) {
      while (s.tendonMarkersGroup.firstChild) {
        s.tendonMarkersGroup.removeChild(s.tendonMarkersGroup.firstChild);
      }
    }
    this._s = null;
  },
});

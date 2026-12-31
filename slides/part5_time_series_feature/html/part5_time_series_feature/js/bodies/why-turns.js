Scene.register('why-turns', {
  setup(api) {
    const svg = api.slide;
    const ns = 'http://www.w3.org/2000/svg';

    const state = {
      step: 1,
      prevStep: 0,
      fromU: 0.5,
      nearThigh: svg.querySelector('#why-turns-near-thigh'),
      lowerLeg: svg.querySelector('#why-turns-lower-leg'),
      foot: svg.querySelector('#why-turns-foot'),
      upperBody: svg.querySelector('#why-turns-upper-body'),
      head: svg.querySelector('#why-turns-head'),
      cableTop: svg.querySelector('#why-turns-cable-top'),
      cableBot: svg.querySelector('#why-turns-cable-bot'),
      ampLed: svg.querySelector('#why-turns-amp-led'),
      recDot: svg.querySelector('#why-turns-rec-dot'),
      waveBg: svg.querySelector('#why-turns-wave-bg'),
      waveFg: svg.querySelector('#why-turns-wave-fg'),
      cursor: svg.querySelector('#why-turns-cursor'),
      cursorDot: svg.querySelector('#why-turns-cursor-dot'),
      reversalsGroup: svg.querySelector('#why-turns-reversals'),
      labelCommands: svg.querySelector('#why-turns-label-commands'),
      tagMean90: svg.querySelector('#why-turns-tag-mean90'),
      cmdKeys: [],
      leaves: [],
      wavePoints: [],
      reversals: [],
      reversalEls: [],
    };

    for (let i = 0; i < 5; i++) {
      const g = svg.querySelector(`#why-turns-key-${i}`);
      const circles = g ? g.querySelectorAll('circle') : [];
      state.cmdKeys.push({
        group: g,
        outer: circles[0] || null,
        inner: circles[1] || null,
      });
    }

    const leafOrigins = [
      [1832, 754, 5.4, 2.2, 0.0],
      [1836, 754, 6.2, 1.8, 1.3],
      [1842, 754, 5.8, 2.4, 2.6],
      [1826, 756, 7.1, 1.7, 0.8],
      [1848, 756, 6.7, 1.9, 2.0],
    ];
    for (let i = 0; i < leafOrigins.length; i++) {
      const el = svg.querySelector(`#why-turns-leaf-${i}`);
      if (el) {
        state.leaves.push({
          el,
          x: leafOrigins[i][0],
          y: leafOrigins[i][1],
          period: leafOrigins[i][2],
          amp: leafOrigins[i][3],
          phase: leafOrigins[i][4],
        });
      }
    }

    // Build an unscaled, illustrative muscle-signal strip with clear local reversals
    const xStart = 124;
    const xEnd = 628;
    const yMid = 748;
    const numSamples = 180;

    function signalY(frac) {
      // Two clear muscle activation bursts with distinct local reversals
      const burst1 = Math.exp(-Math.pow((frac - 0.24) / 0.16, 2));
      const burst2 = Math.exp(-Math.pow((frac - 0.74) / 0.17, 2));
      const env = 0.18 + 0.82 * Math.max(burst1, burst2);
      const carrier =
        Math.sin(frac * Math.PI * 13.5 + 0.3) * 0.68 +
        Math.sin(frac * Math.PI * 22.0 - 0.8) * 0.32;
      return yMid - carrier * env * 68;
    }

    const pts = [];
    for (let i = 0; i <= numSamples; i++) {
      const frac = i / numSamples;
      const x = xStart + frac * (xEnd - xStart);
      const y = signalY(frac);
      pts.push({ x, y, frac });
    }
    state.wavePoints = pts;

    // Build full background trace path
    let dFull = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
    for (let i = 1; i < pts.length; i++) {
      dFull += ` L ${pts[i].x.toFixed(1)} ${pts[i].y.toFixed(1)}`;
    }
    if (state.waveBg) state.waveBg.setAttribute('d', dFull);
    if (state.waveFg) state.waveFg.setAttribute('d', dFull);

    // Detect local extrema (slope sign changes) and create small reversal markers
    const revs = [];
    for (let i = 2; i < pts.length - 2; i++) {
      const dyPrev = pts[i].y - pts[i - 1].y;
      const dyNext = pts[i + 1].y - pts[i].y;
      const isPeak = dyPrev <= 0 && dyNext > 0;
      const isValley = dyPrev >= 0 && dyNext < 0;
      if (isPeak || isValley) {
        const amp = Math.abs(pts[i].y - yMid);
        if (amp > 14) {
          revs.push({
            x: pts[i].x,
            y: pts[i].y,
            frac: pts[i].frac,
            dir: isPeak ? -1 : 1, // -1 = top peak, +1 = bottom valley
          });
        }
      }
    }
    state.reversals = revs;

    if (state.reversalsGroup) {
      state.reversalsGroup.replaceChildren();
      for (let i = 0; i < revs.length; i++) {
        const r = revs[i];
        const g = document.createElementNS(ns, 'g');

        const tick = document.createElementNS(ns, 'line');
        tick.setAttribute('x1', r.x.toFixed(1));
        tick.setAttribute('y1', (r.y + r.dir * 6).toFixed(1));
        tick.setAttribute('x2', r.x.toFixed(1));
        tick.setAttribute('y2', (r.y + r.dir * 16).toFixed(1));
        tick.setAttribute('stroke', 'var(--sk-accent)');
        tick.setAttribute('stroke-width', '2.5');

        const dot = document.createElementNS(ns, 'circle');
        dot.setAttribute('cx', r.x.toFixed(1));
        dot.setAttribute('cy', r.y.toFixed(1));
        dot.setAttribute('r', '4.8');
        dot.setAttribute('fill', 'var(--sk-accent)');
        dot.setAttribute('stroke', 'var(--sk-card)');
        dot.setAttribute('stroke-width', '2');

        g.appendChild(tick);
        g.appendChild(dot);
        state.reversalsGroup.appendChild(g);
        state.reversalEls.push({ g, dot, tick, x: r.x, y: r.y });
      }
    }

    this._state = state;
  },

  _legU(step, t, stepStarted) {
    // Even illustrative oscillation (period 4.8s)
    // u = 0 => flexed, u = 1 => extended
    // Step 1 starts flexing (heading toward 0), Step 2 extends (heading toward 1), Step 3 flexes again
    const omega = (Math.PI * 2) / 4.8;
    const basePhase = step === 2 ? Math.PI * 1.15 : Math.PI * 0.2;
    const elapsed = Math.max(0, t - stepStarted);
    return 0.5 + 0.5 * Math.cos(omega * elapsed + basePhase);
  },

  step(n, api) {
    const s = this._state;
    if (!s) return;
    const prev = s.step;
    const tNow = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;

    if (s.prevStep > 0 && prev !== n) {
      s.fromU = this._legU(prev, tNow, s._lastStepStarted || 0);
    } else {
      s.fromU = this._legU(n, tNow, tNow);
    }

    s.prevStep = prev;
    s.step = n;
    s._lastStepStarted = tNow;
  },

  draw(api, t, dt) {
    const s = this._state;
    if (!s) return;

    const step = s.step || 1;
    const stepStarted = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    const sinceStep = Math.max(0, t - stepStarted);

    // Smooth step blend for leg phase so transitions never jump
    const blend = Math.min(1, sinceStep / 0.55);
    const smoothBlend = blend * blend * (3 - 2 * blend);
    const targetU = this._legU(step, t, stepStarted);
    const u = s.prevStep > 0 && s.prevStep !== step
      ? s.fromU + (targetU - s.fromU) * smoothBlend
      : targetU;

    // 1. Main motion: 2-link IK for seated leg sliding flush on foot board
    const HIP_X = 906;
    const HIP_Y = 662;
    const L1 = 172;
    const L2 = 138;
    const ANKLE_Y = 794;
    const ankleX = 1055 + u * 112; // slides 112 px smoothly on board

    const dx = ankleX - HIP_X;
    const dy = ANKLE_Y - HIP_Y;
    const dist = Math.hypot(dx, dy);
    const clampedD = Math.min(L1 + L2 - 2, Math.max(Math.abs(L1 - L2) + 2, dist));
    const baseAng = Math.atan2(dy, dx);
    const cosAlpha = (L1 * L1 + clampedD * clampedD - L2 * L2) / (2 * L1 * clampedD);
    const alpha = Math.acos(Math.max(-1, Math.min(1, cosAlpha)));
    const thighRad = baseAng - alpha;
    const thighDeg = (thighRad * 180) / Math.PI;

    const kneeX = HIP_X + L1 * Math.cos(thighRad);
    const kneeY = HIP_Y + L1 * Math.sin(thighRad);

    const legRad = Math.atan2(-(ankleX - kneeX), ANKLE_Y - kneeY);
    const legDeg = (legRad * 180) / Math.PI;

    if (s.nearThigh) {
      s.nearThigh.setAttribute('transform', `translate(${HIP_X} ${HIP_Y}) rotate(${thighDeg.toFixed(2)})`);
    }
    if (s.lowerLeg) {
      s.lowerLeg.setAttribute('transform', `translate(${kneeX.toFixed(2)} ${kneeY.toFixed(2)}) rotate(${legDeg.toFixed(2)})`);
    }
    if (s.foot) {
      const toeTilt = -u * 2.5;
      s.foot.setAttribute('transform', `translate(${ankleX.toFixed(2)} ${ANKLE_Y}) rotate(${toeTilt.toFixed(2)})`);
    }

    // Update dynamic electrode lead cables from moving calf to amplifier jacks
    const cosL = Math.cos(legRad);
    const sinL = Math.sin(legRad);
    const e1x = kneeX + (-14) * cosL - 48 * sinL;
    const e1y = kneeY + (-14) * sinL + 48 * cosL;
    const e2x = kneeX + (-12) * cosL - 78 * sinL;
    const e2y = kneeY + (-12) * sinL + 78 * cosL;

    const sag = 24 - u * 8;
    if (s.cableTop) {
      const c1x = (e1x + 1392) * 0.45;
      const c1y = Math.max(e1y, 760) + sag;
      const c2x = (e1x + 1392) * 0.72;
      const c2y = 796 + sag * 0.35;
      s.cableTop.setAttribute(
        'd',
        `M ${e1x.toFixed(1)} ${e1y.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)} ${c2x.toFixed(1)} ${c2y.toFixed(1)} 1392 801`
      );
    }
    if (s.cableBot) {
      const c1x = (e2x + 1392) * 0.46;
      const c1y = Math.max(e2y, 774) + sag * 0.9;
      const c2x = (e2x + 1392) * 0.74;
      const c2y = 810 + sag * 0.3;
      s.cableBot.setAttribute(
        'd',
        `M ${e2x.toFixed(1)} ${e2y.toFixed(1)} C ${c1x.toFixed(1)} ${c1y.toFixed(1)} ${c2x.toFixed(1)} ${c2y.toFixed(1)} 1392 814`
      );
    }

    // 2. Consequence motion: sweeping unscaled cursor across signal strip
    const sweepPeriod = 6.8;
    const cursorFrac = (t % sweepPeriod) / sweepPeriod;
    const pts = s.wavePoints;
    const exactIdx = cursorFrac * (pts.length - 1);
    const idx0 = Math.floor(exactIdx);
    const idx1 = Math.min(pts.length - 1, idx0 + 1);
    const f = exactIdx - idx0;
    const curX = pts[idx0].x + (pts[idx1].x - pts[idx0].x) * f;
    const curY = pts[idx0].y + (pts[idx1].y - pts[idx0].y) * f;

    if (s.cursor) {
      s.cursor.setAttribute('transform', `translate(${curX.toFixed(1)} 0)`);
    }
    if (s.cursorDot) {
      s.cursorDot.setAttribute('cy', curY.toFixed(1));
    }

    // Draw fresh foreground trace up to cursor position
    if (s.waveFg && pts.length > 1) {
      let dFg = `M ${pts[0].x.toFixed(1)} ${pts[0].y.toFixed(1)}`;
      for (let i = 1; i <= idx0; i++) {
        dFg += ` L ${pts[i].x.toFixed(1)} ${pts[i].y.toFixed(1)}`;
      }
      dFg += ` L ${curX.toFixed(1)} ${curY.toFixed(1)}`;
      s.waveFg.setAttribute('d', dFg);
    }

    // Amplifier LED & strip recording dot subtle pulse with live signal magnitude
    const sigMag = Math.min(1, Math.abs(curY - 748) / 56);
    if (s.ampLed) {
      s.ampLed.setAttribute('opacity', (0.45 + 0.55 * sigMag).toFixed(2));
    }
    if (s.recDot) {
      const pulse = 0.55 + 0.45 * Math.sin(t * 3.2);
      s.recDot.setAttribute('opacity', pulse.toFixed(2));
    }

    // Step 2+: Show '5 commands', 'Mean 90%', and light one command key in turn
    const showStep2 = step >= 2;
    const fade2 = showStep2 ? Math.min(1, (step === 2 ? sinceStep : 1) / 0.35) : 0;

    if (s.labelCommands) {
      s.labelCommands.setAttribute('visibility', showStep2 ? 'visible' : 'hidden');
      s.labelCommands.setAttribute('opacity', fade2.toFixed(2));
    }
    if (s.tagMean90) {
      s.tagMean90.setAttribute('visibility', showStep2 ? 'visible' : 'hidden');
      s.tagMean90.setAttribute('opacity', fade2.toFixed(2));
    }

    const activeKeyIdx = showStep2 ? Math.floor((t / 1.35) % 5) : -1;
    for (let i = 0; i < s.cmdKeys.length; i++) {
      const key = s.cmdKeys[i];
      const isLit = i === activeKeyIdx;
      if (key.outer) {
        key.outer.setAttribute('fill', isLit ? 'var(--sk-accent-soft)' : 'var(--sk-pale)');
        key.outer.setAttribute('stroke', isLit ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        key.outer.setAttribute('stroke-width', isLit ? '4' : '3');
      }
      if (key.inner) {
        key.inner.setAttribute('fill', isLit ? 'var(--sk-accent)' : 'var(--sk-card)');
        key.inner.setAttribute('stroke', isLit ? 'var(--sk-accent)' : 'var(--sk-pale-border)');
      }
    }

    // Step 3: Show small marks where the curve changes direction, pulsing as cursor sweeps past
    const showStep3 = step >= 3;
    const fade3 = showStep3 ? Math.min(1, sinceStep / 0.35) : 0;
    if (s.reversalsGroup) {
      s.reversalsGroup.setAttribute('visibility', showStep3 ? 'visible' : 'hidden');
      s.reversalsGroup.setAttribute('opacity', fade3.toFixed(2));
    }
    if (showStep3) {
      for (let i = 0; i < s.reversalEls.length; i++) {
        const rev = s.reversalEls[i];
        const distToCursor = Math.abs(curX - rev.x);
        const near = distToCursor < 18 ? 1 - distToCursor / 18 : 0;
        const rSize = 4.6 + near * 2.8;
        rev.dot.setAttribute('r', rSize.toFixed(2));
      }
    }

    // 3. Quiet ambient movements: breathing torso, gentle head micro-nod, swaying plant leaves
    const breathY = Math.sin((t * Math.PI * 2) / 4.2) * 2.2;
    if (s.upperBody) {
      s.upperBody.setAttribute('transform', `translate(0 ${breathY.toFixed(2)})`);
    }
    if (s.head) {
      const headTilt = Math.sin((t * Math.PI * 2) / 5.7 + 0.6) * 1.4;
      s.head.setAttribute('transform', `rotate(${headTilt.toFixed(2)} 898 514)`);
    }
    for (let i = 0; i < s.leaves.length; i++) {
      const lf = s.leaves[i];
      const sway = Math.sin((t * Math.PI * 2) / lf.period + lf.phase) * lf.amp;
      lf.el.setAttribute('transform', `translate(${lf.x} ${lf.y}) rotate(${sway.toFixed(2)})`);
    }
  },

  dispose() {
    this._state = null;
  },
});

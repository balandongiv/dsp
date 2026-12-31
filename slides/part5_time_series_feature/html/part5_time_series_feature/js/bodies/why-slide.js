Scene.register('why-slide', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#why-slide-' + id);

    this.el = {
      stripClipRect: q('strip-clip-rect'),
      pathScroll: q('path-scroll'),
      stripTicks: q('strip-ticks'),
      footprints: q('footprints'),
      waveform: q('waveform'),
      waveformShadow: q('waveform-shadow'),
      sporadicBlip: q('sporadic-blip'),
      sporadicDot: q('sporadic-dot'),
      sporadicGroup: q('sporadic-group'),
      p2Shadow: q('p2-shadow'),
      p2Upper: q('p2-upper'),
      p2Head: q('p2-head'),
      p2ArmFront: q('p2-arm-front'),
      p2ArmBack: q('p2-arm-back'),
      p2Arc: q('p2-arc'),
      bag: q('bag'),
      windowGroup: q('window-group'),
      cursor: q('cursor'),
      cursorBead: q('cursor-bead'),
      walkerGroup: q('walker-group'),
      walkerShadow: q('walker-shadow'),
      walkerBody: q('walker-body'),
      walkerHead: q('walker-head'),
      walkerLegBack: q('walker-leg-back'),
      walkerShinBack: q('walker-shin-back'),
      walkerLegFront: q('walker-leg-front'),
      walkerShinFront: q('walker-shin-front'),
      walkerArmBack: q('walker-arm-back'),
      walkerForearmBack: q('walker-forearm-back'),
      walkerArmFront: q('walker-arm-front'),
      walkerForearmFront: q('walker-forearm-front'),
      sensorPulse1: q('sensor-pulse-1'),
      sensorPulse2: q('sensor-pulse-2'),
      telemetryLine: q('telemetry-line'),
    };

    // Motion constants: 1 full gait cycle = 2 strides = 240 px in 1.9 s (~126.3 px/s)
    this.GAIT_PERIOD = 1.9;
    this.CYCLE_PX = 240;
    this.WALK_SPEED = this.CYCLE_PX / this.GAIT_PERIOD;

    // Build scrolling paving stone seams (period = 240 px)
    if (this.el.pathScroll) {
      this.el.pathScroll.replaceChildren();
      for (let x = -240; x <= 2160; x += 120) {
        const line = document.createElementNS(svgNS, 'line');
        line.setAttribute('x1', String(x));
        line.setAttribute('y1', '735');
        line.setAttribute('x2', String(x));
        line.setAttribute('y2', '752');
        line.setAttribute('stroke', 'var(--sk-pale-border)');
        line.setAttribute('stroke-width', '2.2');
        this.el.pathScroll.appendChild(line);

        const joint = document.createElementNS(svgNS, 'line');
        joint.setAttribute('x1', String(x + 60));
        joint.setAttribute('y1', '846');
        joint.setAttribute('x2', String(x + 60));
        joint.setAttribute('y2', '864');
        joint.setAttribute('stroke', 'var(--sk-pale-border)');
        joint.setAttribute('stroke-width', '2.2');
        this.el.pathScroll.appendChild(joint);
      }
    }

    // Build scrolling unscaled tick marks on the recording strip (period = 240 px)
    if (this.el.stripTicks) {
      this.el.stripTicks.replaceChildren();
      for (let x = -240; x <= 2160; x += 30) {
        const major = (x % 120 === 0);
        const h = major ? 9 : 5;
        const tTop = document.createElementNS(svgNS, 'line');
        tTop.setAttribute('x1', String(x));
        tTop.setAttribute('y1', '766');
        tTop.setAttribute('x2', String(x));
        tTop.setAttribute('y2', String(766 + h));
        tTop.setAttribute('stroke', major ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)');
        tTop.setAttribute('stroke-width', major ? '2.2' : '1.6');
        this.el.stripTicks.appendChild(tTop);

        const tBot = document.createElementNS(svgNS, 'line');
        tBot.setAttribute('x1', String(x));
        tBot.setAttribute('y1', '838');
        tBot.setAttribute('x2', String(x));
        tBot.setAttribute('y2', String(838 - h));
        tBot.setAttribute('stroke', major ? 'var(--sk-blue-line)' : 'var(--sk-pale-border)');
        tBot.setAttribute('stroke-width', major ? '2.2' : '1.6');
        this.el.stripTicks.appendChild(tBot);
      }
    }

    // Build alternating left/right shoe footprints along the recording strip (period = 240 px)
    if (this.el.footprints) {
      this.el.footprints.replaceChildren();
      for (let x = -240; x <= 2160; x += 240) {
        const useL = document.createElementNS(svgNS, 'use');
        useL.setAttribute('href', '#why-slide-foot-l');
        useL.setAttribute('x', String(x + 40));
        useL.setAttribute('y', '792');
        this.el.footprints.appendChild(useL);

        const useR = document.createElementNS(svgNS, 'use');
        useR.setAttribute('href', '#why-slide-foot-r');
        useR.setAttribute('x', String(x + 160));
        useR.setAttribute('y', '814');
        this.el.footprints.appendChild(useR);
      }
    }

    // Pre-build smooth periodic gait waveform path (period = 240 px, spans -240 to 2160)
    // Each 120 px stride has a clean heel-strike peak + stance dip + push-off crest
    if (this.el.waveform && this.el.waveformShadow) {
      const pts = [];
      for (let x = -240; x <= 2160; x += 6) {
        const y = this._waveY(x);
        pts.push((x === -240 ? 'M' : 'L') + x + ' ' + y.toFixed(1));
      }
      const d = pts.join(' ');
      this.el.waveform.setAttribute('d', d);
      this.el.waveformShadow.setAttribute('d', d);
    }

    this.currentStep = 1;
    this.prevStep = 1;
    this.step(1, api);
  },

  _waveY(worldX) {
    // Periodic walking-gait signal aligned with stride spacing (120 px per step, 240 px per full cycle)
    const phase = (worldX / 120) * Math.PI * 2;
    const primary = -18 * Math.sin(phase) - 8 * Math.sin(2 * phase + 0.55);
    const asymmetry = 2.5 * Math.cos(phase * 0.5);
    return 802 + primary + asymmetry;
  },

  _smoothstep(u) {
    const c = u < 0 ? 0 : (u > 1 ? 1 : u);
    return c * c * (3 - 2 * c);
  },

  step(n, api) {
    this.prevStep = this.currentStep || 1;
    this.currentStep = n;
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.walkerGroup) return;

    const step = this.currentStep || 1;
    const tStep = Math.max(0, t - (api.stepStarted || 0));
    const trans = this._smoothstep(tStep / 0.95);

    // 1. Walker screen X position per step (smoothly advances across the slide without jumping)
    const step1X = 760 + 380 * this._smoothstep(t / 3.8);
    const targetX = step === 1 ? step1X : (step === 2 ? 1330 : 1530);
    const fromX = this.prevStep === 1 ? Math.min(1140, step1X) : (this.prevStep === 2 ? 1330 : 1530);
    const walkerX = step === 1 ? step1X : (fromX + (targetX - fromX) * trans);

    // 2. Total ground distance walked so feet never slip on the path
    const totalWalked = t * this.WALK_SPEED;
    const groundScroll = totalWalked - (walkerX - 760);
    const modScroll = ((groundScroll % this.CYCLE_PX) + this.CYCLE_PX) % this.CYCLE_PX;

    // Scroll paving seams, strip ticks, footprints, and periodic gait waveform together
    const scrollTransform = 'translate(' + (-modScroll).toFixed(2) + ' 0)';
    if (el.pathScroll) el.pathScroll.setAttribute('transform', scrollTransform);
    if (el.stripTicks) el.stripTicks.setAttribute('transform', scrollTransform);
    if (el.footprints) el.footprints.setAttribute('transform', scrollTransform);
    if (el.waveform) el.waveform.setAttribute('transform', scrollTransform);
    if (el.waveformShadow) el.waveformShadow.setAttribute('transform', scrollTransform);

    // 3. Sliding window frame & advancing cursor
    if (el.windowGroup) {
      el.windowGroup.setAttribute('transform', 'translate(' + walkerX.toFixed(2) + ' 0)');
    }

    // In Step 3, the cursor sweeps gently across the leading span of the 1-2 s frame
    let cursorLocalX = -34;
    if (step === 3) {
      const sweep = 0.5 - 0.5 * Math.cos(tStep * 1.15);
      cursorLocalX = -34 - 220 * (0.15 * trans * sweep);
    }
    if (el.cursor) {
      el.cursor.setAttribute('transform', 'translate(' + cursorLocalX.toFixed(2) + ' 0)');
    }

    // Place the orange cursor bead right on the waveform at the cursor's X position
    const cursorScreenX = walkerX + cursorLocalX;
    const cursorWaveY = this._waveY(cursorScreenX + modScroll);
    if (el.cursorBead) {
      el.cursorBead.setAttribute('cy', cursorWaveY.toFixed(1));
    }

    // Clip recording strip so it unrolls cleanly right up to the leading cursor / walker
    if (el.stripClipRect) {
      const clipW = Math.max(0, walkerX - 24);
      el.stripClipRect.setAttribute('width', clipW.toFixed(1));
    }

    // 4. Articulated Walking Cycle (continuous, natural phase)
    const omega = (Math.PI * 2) / this.GAIT_PERIOD;
    const phi = t * omega;
    const phiBack = phi + Math.PI;

    // Subtle vertical body bob (2 peaks per full gait cycle) + quiet breathing
    const bob = -7 * Math.abs(Math.sin(phi)) + 1.4 * Math.sin(t * 2.1);
    const lean = 4.5 + 1.2 * Math.sin(phi * 2);

    // Front leg hip & knee angles
    const hipF = 24 * Math.sin(phi);
    const kneeF = 6 + 34 * Math.max(0, -Math.cos(phi + 0.35));

    // Back leg hip & knee angles (180 deg out of phase)
    const hipB = 24 * Math.sin(phiBack);
    const kneeB = 6 + 34 * Math.max(0, -Math.cos(phiBack + 0.35));

    // Counter-swinging arms (opposite to legs)
    const armF = -22 * Math.sin(phi) + 4;
    const forearmF = -24 - 14 * Math.max(0, -Math.sin(phi));
    const armB = -22 * Math.sin(phiBack) + 2;
    const forearmB = -18 - 12 * Math.max(0, -Math.sin(phiBack));

    // Apply walker transforms
    el.walkerGroup.setAttribute('transform', 'translate(' + walkerX.toFixed(2) + ' 844)');
    el.walkerBody.setAttribute('transform', 'translate(0 ' + (-194 + bob).toFixed(2) + ') rotate(' + lean.toFixed(2) + ')');
    el.walkerHead.setAttribute('transform', 'translate(4 -144) rotate(' + (-lean * 0.65 + 1.2 * Math.sin(phi * 2 - 0.6)).toFixed(2) + ')');

    el.walkerLegFront.setAttribute('transform', 'translate(4 ' + (-194 + bob * 0.6).toFixed(2) + ') rotate(' + hipF.toFixed(2) + ')');
    el.walkerShinFront.setAttribute('transform', 'translate(0 90) rotate(' + kneeF.toFixed(2) + ')');

    el.walkerLegBack.setAttribute('transform', 'translate(-4 ' + (-194 + bob * 0.6).toFixed(2) + ') rotate(' + hipB.toFixed(2) + ')');
    el.walkerShinBack.setAttribute('transform', 'translate(0 90) rotate(' + kneeB.toFixed(2) + ')');

    el.walkerArmFront.setAttribute('transform', 'translate(-4 ' + (-316 + bob).toFixed(2) + ') rotate(' + armF.toFixed(2) + ')');
    el.walkerForearmFront.setAttribute('transform', 'translate(2 58) rotate(' + forearmF.toFixed(2) + ')');

    el.walkerArmBack.setAttribute('transform', 'translate(2 ' + (-316 + bob).toFixed(2) + ') rotate(' + armB.toFixed(2) + ')');
    el.walkerForearmBack.setAttribute('transform', 'translate(4 58) rotate(' + forearmB.toFixed(2) + ')');

    if (el.walkerShadow) {
      const rx = 68 + 10 * Math.abs(Math.sin(phi));
      el.walkerShadow.setAttribute('rx', rx.toFixed(1));
    }

    // 5. Quiet continuous wrist-sensor signal pulse + dynamic telemetry link
    const p1 = (t * 0.9) % 1;
    const p2 = ((t * 0.9) + 0.45) % 1;
    if (el.sensorPulse1) {
      el.sensorPulse1.setAttribute('opacity', (Math.sin(p1 * Math.PI) * 0.95).toFixed(2));
    }
    if (el.sensorPulse2) {
      el.sensorPulse2.setAttribute('opacity', (Math.sin(p2 * Math.PI) * 0.75).toFixed(2));
    }
    if (el.telemetryLine) {
      // Approximate wrist position in walker local coords
      const radA = (armF * Math.PI) / 180;
      const radF = ((armF + forearmF) * Math.PI) / 180;
      const wristX = -4 - 58 * Math.sin(radA) - 52 * Math.sin(radF);
      const wristY = -316 + bob + 58 * Math.cos(radA) + 52 * Math.cos(radF);
      el.telemetryLine.setAttribute('x1', wristX.toFixed(1));
      el.telemetryLine.setAttribute('y1', wristY.toFixed(1));
      el.telemetryLine.setAttribute('x2', cursorLocalX.toFixed(1));
      el.telemetryLine.setAttribute('y2', (cursorWaveY - 844).toFixed(1));
    }

    // 6. Step 2 & 3 only: Second person rare bend-and-pick-up-bag movement (strictly hidden in Step 1!)
    const showSporadic = step >= 2;
    const spOpacity = !showSporadic ? 0 : (this.prevStep === 1 ? trans : 1);

    if (el.sporadicGroup) {
      el.sporadicGroup.setAttribute('opacity', spOpacity.toFixed(3));
    }
    if (el.sporadicBlip) {
      el.sporadicBlip.setAttribute('opacity', spOpacity.toFixed(3));
    }

    if (showSporadic && el.p2Upper && el.bag) {
      // Independent slow sporadic cycle (5.2 s): stand calm -> bend down -> grab & lift bag -> hold -> set down
      const cyc = (t % 5.2) / 5.2;
      let bend = 0;      // 0 = upright, 1 = bent down to bag
      let lift = 0;      // 0 = bag on ground, 1 = bag lifted

      if (cyc < 0.24) {
        bend = this._smoothstep(cyc / 0.24);
      } else if (cyc < 0.34) {
        bend = 1;
      } else if (cyc < 0.62) {
        const u = this._smoothstep((cyc - 0.34) / 0.28);
        bend = 1 - u * 0.85;
        lift = u;
      } else if (cyc < 0.74) {
        bend = 0.15;
        lift = 1;
      } else if (cyc < 0.90) {
        const u = this._smoothstep((cyc - 0.74) / 0.16);
        bend = 0.15 + u * 0.85;
        lift = 1 - u;
      } else {
        const u = this._smoothstep((cyc - 0.90) / 0.10);
        bend = 1 - u;
        lift = 0;
      }

      const breathe = 1.2 * Math.sin(t * 1.9);
      const torsoAngle = bend * 52;
      const headAngle = -bend * 22 + breathe * 0.5;
      const reachAngle = -bend * 34 - lift * 14;
      const backArmAngle = bend * 18;

      el.p2Upper.setAttribute('transform', 'translate(496 ' + (678 + breathe).toFixed(2) + ') rotate(' + torsoAngle.toFixed(2) + ')');
      el.p2Head.setAttribute('transform', 'translate(4 -142) rotate(' + headAngle.toFixed(2) + ')');
      el.p2ArmFront.setAttribute('transform', 'translate(8 -114) rotate(' + reachAngle.toFixed(2) + ')');
      el.p2ArmBack.setAttribute('transform', 'translate(-8 -116) rotate(' + backArmAngle.toFixed(2) + ')');

      // Bag follows the lifting hand smoothly
      const bagX = 596 - lift * 38;
      const bagY = 806 - lift * 52;
      const bagRot = -lift * 6;
      el.bag.setAttribute('transform', 'translate(' + bagX.toFixed(1) + ' ' + bagY.toFixed(1) + ') rotate(' + bagRot.toFixed(1) + ')');

      if (el.p2Arc) {
        const arcVis = (lift > 0.08 && lift < 0.95) ? Math.sin(lift * Math.PI) * 0.9 : 0;
        el.p2Arc.setAttribute('opacity', arcVis.toFixed(2));
      }
      if (el.sporadicDot) {
        const r = 5.5 + 2.2 * Math.max(bend, lift);
        el.sporadicDot.setAttribute('r', r.toFixed(1));
      }
    }
  },

  dispose() {},
});

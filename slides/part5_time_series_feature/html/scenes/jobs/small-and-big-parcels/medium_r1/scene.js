Scene.register('small-and-big-parcels', {
  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#small-and-big-parcels-' + id);

    this.els = {
      boxes: [
        { liq: q('liq-s1-1'), wave: q('wave-s1-1'), bub: q('bub-s1-1'), x0: 780, cx: 834, bx: 810, freq: 1.45, phase: 0.2, bubPeriod: 6.1, isThird: false },
        { liq: q('liq-s1-2'), wave: q('wave-s1-2'), bub: q('bub-s1-2'), x0: 938, cx: 992, bx: 1018, freq: 1.25, phase: 1.9, bubPeriod: 7.3, isThird: false },
        { liq: q('liq-s1-3'), wave: q('wave-s1-3'), bub: q('bub-s1-3'), x0: 1096, cx: 1150, bx: 1174, freq: 1.8, phase: 0.7, bubPeriod: 5.0, isThird: true },
        { liq: q('liq-s2-1'), wave: q('wave-s2-1'), bub: q('bub-s2-1'), x0: 1348, cx: 1402, bx: 1378, freq: 1.35, phase: 2.8, bubPeriod: 6.6, isThird: false },
        { liq: q('liq-s2-2'), wave: q('wave-s2-2'), bub: q('bub-s2-2'), x0: 1506, cx: 1560, bx: 1586, freq: 1.55, phase: 4.1, bubPeriod: 5.9, isThird: false },
        { liq: q('liq-s2-3'), wave: q('wave-s2-3'), bub: q('bub-s2-3'), x0: 1664, cx: 1718, bx: 1742, freq: 1.9, phase: 3.3, bubPeriod: 4.7, isThird: true },
      ],
      tailsS1: q('tails-s1-3'),
      tailsS2: q('tails-s2-3'),
      wheelS1: q('wheel-s1-3'),
      wheelS2: q('wheel-s2-3'),
      wheelIdle1: q('wheel-s1-1'),
      wheelIdle2: q('wheel-s1-2'),
      wheelIdle3: q('wheel-s2-1'),
      wheelIdle4: q('wheel-s2-2'),
      pipeFlowS1: q('pipe-flow-s1'),
      pipeFlowS2: q('pipe-flow-s2'),
      flowSumStream: q('flow-sum-stream'),
      dripSum1: q('drip-sum-1'),
      dripSum2: q('drip-sum-2'),
      dripProd1: q('drip-prod-1'),
      dripProd2: q('drip-prod-2'),
      sumP3: q('sum-p3'),
      sumWave: q('sum-wave'),
      sumRipple: q('sum-ripple'),
      sumBub1: q('sum-bub-1'),
      sumBub2: q('sum-bub-2'),
      sumDeltaBar: q('sum-delta-bar'),
      sumDeltaDot: q('sum-delta-dot'),
      prodFront: q('prod-front'),
      prodSide: q('prod-side'),
      prodTopBase: q('prod-top-base'),
      prodTopTint: q('prod-top-tint'),
      prodRip1: q('prod-rip1'),
      prodRip2: q('prod-rip2'),
      prodTopEdge: q('prod-top-edge'),
      prodCaliper: q('prod-caliper'),
      prodHeightBar: q('prod-height-bar'),
    };

    this.F_FULL = 0.90;
    this.F_MIN = 0.06;
    this.BOX_BOTTOM = 442;
    this.BOX_MAX_H = 94;
    this.SUM_P3_BASE = 677.6;
    this.SUM_MAX_UNIT = 68;
    this.SUM_START_Y = 616.4;

    this.P_OX = 1422;
    this.P_OY = 796;
    this.P_W = 186 * this.F_FULL;
    this.P_DX = 88 * this.F_FULL;
    this.P_DY = 52 * this.F_FULL;
    this.P_MAX_H = 152;

    this.currentStep = 0;
    this.startF3 = this.F_FULL;
    this.lastF3 = this.F_FULL;
    this.stepOrigin = 0;
    this.lastT = 0;
    this.dashPhase = 0;
  },

  step(n, api) {
    const tNow = (api && typeof api.stepStarted === 'number') ? api.stepStarted : this.lastT;
    if (n === 2 && (this.currentStep === 0 || this.lastF3 > 0.55)) {
      this.startF3 = this.F_MIN;
    } else {
      this.startF3 = this.lastF3;
    }
    this.currentStep = n;
    this.stepOrigin = tNow;
  },

  easeCos(p) {
    const c = Math.max(0, Math.min(1, p));
    return 0.5 - 0.5 * Math.cos(Math.PI * c);
  },

  easeCosDeriv(p) {
    const c = Math.max(0, Math.min(1, p));
    return 0.5 * Math.PI * Math.sin(Math.PI * c);
  },

  computeState(t) {
    const u = Math.max(0, t - this.stepOrigin);
    let f3 = this.F_FULL;
    let vel = 0;
    let mode = 'idle';

    if (this.currentStep === 1) {
      const dur = 5.0;
      if (u <= dur) {
        const p = u / dur;
        const e = this.easeCos(p);
        f3 = this.startF3 + (this.F_MIN - this.startF3) * e;
        vel = ((this.F_MIN - this.startF3) / dur) * this.easeCosDeriv(p);
        mode = 'drain';
      } else {
        f3 = this.F_MIN;
        vel = 0;
        mode = 'low';
      }
    } else if (this.currentStep === 2) {
      const riseDur = 4.6;
      const topHold = 1.9;
      if (u <= riseDur) {
        const p = u / riseDur;
        const e = this.easeCos(p);
        f3 = this.startF3 + (this.F_FULL - this.startF3) * e;
        vel = ((this.F_FULL - this.startF3) / riseDur) * this.easeCosDeriv(p);
        mode = 'fill';
      } else if (u <= riseDur + topHold) {
        f3 = this.F_FULL;
        vel = 0;
        mode = 'high';
      } else {
        const cyc = (u - riseDur - topHold) % 14.0;
        if (cyc < 4.8) {
          const p = cyc / 4.8;
          f3 = this.F_FULL + (this.F_MIN - this.F_FULL) * this.easeCos(p);
          vel = ((this.F_MIN - this.F_FULL) / 4.8) * this.easeCosDeriv(p);
          mode = 'drain';
        } else if (cyc < 7.0) {
          f3 = this.F_MIN;
          vel = 0;
          mode = 'low';
        } else if (cyc < 11.8) {
          const p = (cyc - 7.0) / 4.8;
          f3 = this.F_MIN + (this.F_FULL - this.F_MIN) * this.easeCos(p);
          vel = ((this.F_FULL - this.F_MIN) / 4.8) * this.easeCosDeriv(p);
          mode = 'fill';
        } else {
          f3 = this.F_FULL;
          vel = 0;
          mode = 'high';
        }
      }
    }

    return { f3, vel, mode };
  },

  draw(api, t, dt) {
    if (!this.els) return;
    const safeDt = Math.max(0, Math.min(0.1, dt || 0.016));
    this.lastT = t;
    const state = this.computeState(t);
    const f3 = state.f3;
    const vel = state.vel;
    const mode = state.mode;
    this.lastF3 = f3;

    const flowIntensity = Math.min(1, Math.abs(vel) * 3.8);
    this.dashPhase -= vel * safeDt * 185;
    if (this.dashPhase > 2000 || this.dashPhase < -2000) this.dashPhase = 0;

    // 1. Six glass parcels (fills, independent surface waves, gentle bubbles)
    for (let i = 0; i < this.els.boxes.length; i++) {
      const b = this.els.boxes[i];
      const f = b.isThird ? f3 : this.F_FULL;
      const h = Math.max(3.5, f * this.BOX_MAX_H);
      const yTop = this.BOX_BOTTOM - h;

      b.liq.setAttribute('y', yTop.toFixed(2));
      b.liq.setAttribute('height', (h + 2).toFixed(2));

      const amp = b.isThird ? (1.2 + flowIntensity * 3.1) : 1.5;
      const s = Math.sin(t * b.freq + b.phase);
      const yMid = (yTop + s * amp).toFixed(2);
      const yOpp = (yTop - s * amp).toFixed(2);
      b.wave.setAttribute('d',
        'M' + b.x0 + ' ' + yTop.toFixed(2) +
        ' Q' + (b.x0 + 27) + ' ' + yMid + ' ' + b.cx + ' ' + yTop.toFixed(2) +
        ' T' + (b.x0 + 108) + ' ' + yOpp
      );

      if (h > 18) {
        const bp = ((t + b.phase * 1.7) % b.bubPeriod) / b.bubPeriod;
        const by = this.BOX_BOTTOM - 6 - bp * (h - 14);
        const bx = b.bx + Math.sin(bp * Math.PI * 3 + b.phase) * 3.5;
        b.bub.setAttribute('cy', by.toFixed(1));
        b.bub.setAttribute('cx', bx.toFixed(1));
        b.bub.setAttribute('opacity', (Math.sin(bp * Math.PI) * 0.65).toFixed(2));
      } else {
        b.bub.setAttribute('opacity', '0');
      }
    }

    // 2. Quiet swaying tails on both third parcels' orange bows + valve rotations
    const sway = Math.sin(t * 2.1) * (1.8 + flowIntensity * 2.5);
    this.els.tailsS1.setAttribute('transform', 'rotate(' + sway.toFixed(2) + ' 0 2)');
    this.els.tailsS2.setAttribute('transform', 'rotate(' + (-sway * 0.85).toFixed(2) + ' 0 2)');

    let wheelAngle = 0;
    if (mode === 'drain') {
      wheelAngle = -26 - flowIntensity * 58 + Math.sin(t * 4.5) * 1.5;
    } else if (mode === 'fill') {
      wheelAngle = 26 + flowIntensity * 58 + Math.sin(t * 4.5) * 1.5;
    } else if (mode === 'low') {
      wheelAngle = -14 + Math.sin(t * 1.6) * 2.5;
    } else {
      wheelAngle = Math.sin(t * 1.1) * 1.8;
    }
    this.els.wheelS1.setAttribute('transform', 'translate(1150 496) rotate(' + wheelAngle.toFixed(2) + ')');
    this.els.wheelS2.setAttribute('transform', 'translate(1718 496) rotate(' + (-wheelAngle).toFixed(2) + ')');

    const idleOsc = Math.sin(t * 0.9) * 1.2;
    this.els.wheelIdle1.setAttribute('transform', 'translate(834 496) rotate(' + idleOsc.toFixed(2) + ')');
    this.els.wheelIdle2.setAttribute('transform', 'translate(992 496) rotate(' + (-idleOsc * 0.9).toFixed(2) + ')');
    this.els.wheelIdle3.setAttribute('transform', 'translate(1402 496) rotate(' + (-idleOsc * 0.7).toFixed(2) + ')');
    this.els.wheelIdle4.setAttribute('transform', 'translate(1560 496) rotate(' + (idleOsc * 0.8).toFixed(2) + ')');

    // 3. Pipe flows and falling drips
    const pipeOp = (mode === 'drain' || mode === 'fill') ? (0.35 + flowIntensity * 0.65) : (mode === 'low' ? 0.25 : 0.14);
    this.els.pipeFlowS1.setAttribute('stroke-dashoffset', this.dashPhase.toFixed(1));
    this.els.pipeFlowS1.setAttribute('opacity', pipeOp.toFixed(2));
    this.els.pipeFlowS2.setAttribute('stroke-dashoffset', this.dashPhase.toFixed(1));
    this.els.pipeFlowS2.setAttribute('opacity', pipeOp.toFixed(2));

    // 4. Sum vessel liquid height (tracks true sum: f1 + f2 + f3)
    const sumH3 = Math.max(3.5, f3 * this.SUM_MAX_UNIT);
    const sumTopY = this.SUM_P3_BASE - sumH3;
    this.els.sumP3.setAttribute('y', sumTopY.toFixed(2));
    this.els.sumP3.setAttribute('height', (sumH3 + 1).toFixed(2));

    const sumAmp = mode === 'drain' || mode === 'fill' ? (1.4 + flowIntensity * 2.8) : 1.1;
    const sw = Math.sin(t * 2.2 + 0.5) * sumAmp;
    this.els.sumWave.setAttribute('d',
      'M900 ' + sumTopY.toFixed(2) +
      ' Q946 ' + (sumTopY - sw).toFixed(2) + ' 992 ' + sumTopY.toFixed(2) +
      ' T1084 ' + (sumTopY + sw).toFixed(2)
    );

    const dropLen = Math.max(0, sumTopY - this.SUM_START_Y);
    this.els.sumDeltaBar.setAttribute('y2', sumTopY.toFixed(2));
    this.els.sumDeltaDot.setAttribute('cy', sumTopY.toFixed(2));
    this.els.sumDeltaDot.setAttribute('opacity', dropLen > 2 ? '1' : '0');

    // Sum stream + drip animation
    if (mode === 'drain' && flowIntensity > 0.12) {
      this.els.flowSumStream.setAttribute('y2', sumTopY.toFixed(2));
      this.els.flowSumStream.setAttribute('stroke-width', (2.8 + flowIntensity * 3.4).toFixed(2));
      this.els.flowSumStream.setAttribute('opacity', (0.45 + flowIntensity * 0.5).toFixed(2));
      const rp = (t * 1.9) % 1;
      this.els.sumRipple.setAttribute('cy', sumTopY.toFixed(2));
      this.els.sumRipple.setAttribute('rx', (6 + rp * 20).toFixed(1));
      this.els.sumRipple.setAttribute('ry', (1.8 + rp * 2.6).toFixed(1));
      this.els.sumRipple.setAttribute('opacity', ((1 - rp) * 0.72).toFixed(2));
      this.els.dripSum1.setAttribute('opacity', '0');
      this.els.dripSum2.setAttribute('opacity', '0');
    } else if (mode === 'low' || (mode === 'drain' && flowIntensity <= 0.12)) {
      this.els.flowSumStream.setAttribute('opacity', '0');
      const d1 = (t * 0.65) % 1;
      const d2 = (t * 0.65 + 0.5) % 1;
      const span = Math.max(20, sumTopY - 576);
      this.els.dripSum1.setAttribute('cy', (576 + d1 * d1 * span).toFixed(1));
      this.els.dripSum1.setAttribute('opacity', (d1 < 0.96 ? 0.92 : 0).toFixed(2));
      this.els.dripSum2.setAttribute('cy', (576 + d2 * d2 * span).toFixed(1));
      this.els.dripSum2.setAttribute('opacity', (d2 < 0.96 ? 0.85 : 0).toFixed(2));
      const rp = (t * 0.65) % 1;
      this.els.sumRipple.setAttribute('cy', sumTopY.toFixed(2));
      this.els.sumRipple.setAttribute('rx', (5 + rp * 16).toFixed(1));
      this.els.sumRipple.setAttribute('ry', (1.5 + rp * 2).toFixed(1));
      this.els.sumRipple.setAttribute('opacity', ((1 - rp) * 0.55).toFixed(2));
    } else {
      this.els.flowSumStream.setAttribute('opacity', mode === 'fill' ? '0.28' : '0');
      this.els.flowSumStream.setAttribute('y2', sumTopY.toFixed(2));
      this.els.flowSumStream.setAttribute('stroke-width', '3');
      this.els.dripSum1.setAttribute('opacity', '0');
      this.els.dripSum2.setAttribute('opacity', '0');
      this.els.sumRipple.setAttribute('opacity', mode === 'fill' ? '0.32' : '0');
      this.els.sumRipple.setAttribute('cy', sumTopY.toFixed(2));
      this.els.sumRipple.setAttribute('rx', (8 + Math.sin(t * 2.5) * 4).toFixed(1));
      this.els.sumRipple.setAttribute('ry', '2.2');
    }

    // Quiet rising bubbles inside sum vessel
    const sb1 = (t / 7.8) % 1;
    const sb2 = ((t + 3.4) / 6.2) % 1;
    this.els.sumBub1.setAttribute('cy', (792 - sb1 * 100).toFixed(1));
    this.els.sumBub1.setAttribute('cx', (934 + Math.sin(sb1 * 8) * 5).toFixed(1));
    this.els.sumBub2.setAttribute('cy', (788 - sb2 * (788 - sumTopY - 12)).toFixed(1));
    this.els.sumBub2.setAttribute('cx', (1026 + Math.cos(sb2 * 7) * 5).toFixed(1));

    // Product pipe drips when resting at low
    if (mode === 'low') {
      const p1 = (t * 0.72 + 0.15) % 1;
      const p2 = (t * 0.72 + 0.65) % 1;
      this.els.dripProd1.setAttribute('cy', (558 + p1 * 230).toFixed(1));
      this.els.dripProd1.setAttribute('opacity', '0.88');
      this.els.dripProd2.setAttribute('cy', (558 + p2 * 230).toFixed(1));
      this.els.dripProd2.setAttribute('opacity', '0.78');
    } else {
      this.els.dripProd1.setAttribute('opacity', '0');
      this.els.dripProd2.setAttribute('opacity', '0');
    }

    // 5. Product glass block geometry (width = f1, depth = f2, height = f3)
    const ph = Math.max(4, f3 * this.P_MAX_H);
    const ox = this.P_OX;
    const oy = this.P_OY;
    const rx = ox + this.P_W;
    const bx = ox + this.P_DX;
    const brx = rx + this.P_DX;
    const by = oy - this.P_DY;
    const tyF = oy - ph;
    const tyB = by - ph;

    const frontPts = ox + ',' + oy + ' ' + rx.toFixed(1) + ',' + oy + ' ' + rx.toFixed(1) + ',' + tyF.toFixed(2) + ' ' + ox + ',' + tyF.toFixed(2);
    const sidePts = rx.toFixed(1) + ',' + oy + ' ' + brx.toFixed(1) + ',' + by.toFixed(1) + ' ' + brx.toFixed(1) + ',' + tyB.toFixed(2) + ' ' + rx.toFixed(1) + ',' + tyF.toFixed(2);
    const topPts = ox + ',' + tyF.toFixed(2) + ' ' + rx.toFixed(1) + ',' + tyF.toFixed(2) + ' ' + brx.toFixed(1) + ',' + tyB.toFixed(2) + ' ' + bx.toFixed(1) + ',' + tyB.toFixed(2);

    this.els.prodFront.setAttribute('points', frontPts);
    this.els.prodSide.setAttribute('points', sidePts);
    this.els.prodTopBase.setAttribute('points', topPts);
    this.els.prodTopTint.setAttribute('points', topPts);
    this.els.prodTopEdge.setAttribute('points',
      ox + ',' + tyF.toFixed(2) + ' ' + rx.toFixed(1) + ',' + tyF.toFixed(2) + ' ' + brx.toFixed(1) + ',' + tyB.toFixed(2)
    );

    const rShift = Math.sin(t * 1.7) * 2.2;
    const r1y = (tyF - this.P_DY * 0.35).toFixed(2);
    const r1xL = (ox + this.P_DX * 0.35 + 4).toFixed(1);
    const r1xR = (rx + this.P_DX * 0.35 - 4).toFixed(1);
    this.els.prodRip1.setAttribute('d',
      'M' + r1xL + ' ' + r1y +
      ' Q' + ((+r1xL + +r1xR) * 0.5).toFixed(1) + ' ' + (+r1y - 2.4 + rShift * 0.5).toFixed(2) + ' ' + r1xR + ' ' + r1y
    );

    const r2y = (tyF - this.P_DY * 0.70).toFixed(2);
    const r2xL = (ox + this.P_DX * 0.70 + 4).toFixed(1);
    const r2xR = (rx + this.P_DX * 0.70 - 4).toFixed(1);
    this.els.prodRip2.setAttribute('d',
      'M' + r2xL + ' ' + r2y +
      ' Q' + ((+r2xL + +r2xR) * 0.5).toFixed(1) + ' ' + (+r2y - 2.0 - rShift * 0.4).toFixed(2) + ' ' + r2xR + ' ' + r2y
    );

    this.els.prodCaliper.setAttribute('transform', 'translate(0 ' + tyB.toFixed(2) + ')');
    this.els.prodHeightBar.setAttribute('y2', tyB.toFixed(2));
  },

  dispose() {
    this.els = null;
  },
});

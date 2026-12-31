Scene.register('why-motor-case', {
  _els: null,
  _step: 1,
  _lastT: 0,
  _stepT0: 0,

  _vibY(u) {
    const env = 0.72 + 0.28 * Math.sin(2 * Math.PI * 2.0 * u - 0.5);
    const val = 13.5 * Math.sin(2 * Math.PI * 5.2 * u)
      + 6.5 * Math.sin(2 * Math.PI * 12.5 * u + 0.6)
      + 3.0 * Math.cos(2 * Math.PI * 19.0 * u);
    return 549 - val * env * 0.96;
  },

  _sndY(u) {
    const env = 0.56 + 0.44 * Math.pow(Math.abs(Math.sin(Math.PI * 2.5 * u + 0.25)), 0.85);
    const val = 16.0 * Math.sin(2 * Math.PI * 7.8 * u + 0.9)
      + 5.5 * Math.sin(2 * Math.PI * 3.1 * u);
    return 647 - val * env * 0.95;
  },

  _sheetY(u) {
    const env = 0.68 + 0.32 * Math.sin(2 * Math.PI * 1.6 * u - 0.2);
    const val = 13.0 * Math.sin(2 * Math.PI * 4.6 * u + 0.2)
      + 5.0 * Math.sin(2 * Math.PI * 10.2 * u + 1.1);
    return 642 - val * env;
  },

  _buildPath(fn, x0, x1, steps) {
    let d = '';
    for (let i = 0; i <= steps; i++) {
      const u = i / steps;
      const x = x0 + (x1 - x0) * u;
      const y = fn(u);
      d += (i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1) + ' ';
    }
    return d.trim();
  },

  _easeOutCubic(x) {
    const c = Math.max(0, Math.min(1, x));
    return 1 - Math.pow(1 - c, 3);
  },

  _easeInOutQuad(x) {
    const c = Math.max(0, Math.min(1, x));
    return c < 0.5 ? 2 * c * c : 1 - Math.pow(-2 * c + 2, 2) / 2;
  },

  setup(api) {
    const s = api.slide;
    if (!s) return;
    const q = (id) => s.querySelector('#' + id);

    this._els = {
      fanBlades: [],
      rotorBars: [],
      couplingTeeth: [],
      shaftKeys: q('why-motor-case-shaft-keys'),
      loadWheel: q('why-motor-case-load-wheel'),
      accel: q('why-motor-case-accelerometer'),
      waves: [
        q('why-motor-case-wave-0'),
        q('why-motor-case-wave-1'),
        q('why-motor-case-wave-2'),
      ],
      pulseVib: q('why-motor-case-pulse-vib'),
      pulseSnd: q('why-motor-case-pulse-snd'),
      cableVib: q('why-motor-case-cable-vib'),
      cableSnd: q('why-motor-case-cable-snd'),
      vibReveal: q('why-motor-case-vib-reveal-rect'),
      sndReveal: q('why-motor-case-snd-reveal-rect'),
      vibBg: q('why-motor-case-vib-bg'),
      vibFg: q('why-motor-case-vib-fg'),
      sndBg: q('why-motor-case-snd-bg'),
      sndFg: q('why-motor-case-snd-fg'),
      cursorSync: q('why-motor-case-cursor-sync'),
      cursorVib: q('why-motor-case-cursor-vib'),
      cursorSnd: q('why-motor-case-cursor-snd'),
      dotVib: q('why-motor-case-dot-vib'),
      dotSnd: q('why-motor-case-dot-snd'),
      led: q('why-motor-case-led'),
      sheet: q('why-motor-case-drawer-sheet'),
      sheetTrace: q('why-motor-case-sheet-trace'),
      sheetDot: q('why-motor-case-sheet-dot'),
      drawerFront: q('why-motor-case-active-drawer-front'),
      drawerShadow: q('why-motor-case-drawer-shadow'),
    };

    for (let i = 0; i < 5; i++) {
      this._els.fanBlades.push(q('why-motor-case-fan-b' + i));
    }
    for (let i = 0; i < 6; i++) {
      this._els.rotorBars.push(q('why-motor-case-rbar-' + i));
    }
    for (let i = 0; i < 5; i++) {
      this._els.couplingTeeth.push(q('why-motor-case-ctooth-' + i));
    }

    const vibD = this._buildPath(this._vibY.bind(this), 886, 1188, 96);
    const sndD = this._buildPath(this._sndY.bind(this), 886, 1188, 96);
    const sheetD = this._buildPath(this._sheetY.bind(this), 1370, 1488, 56);

    if (this._els.vibBg) this._els.vibBg.setAttribute('d', vibD);
    if (this._els.vibFg) this._els.vibFg.setAttribute('d', vibD);
    if (this._els.sndBg) this._els.sndBg.setAttribute('d', sndD);
    if (this._els.sndFg) this._els.sndFg.setAttribute('d', sndD);
    if (this._els.sheetTrace) this._els.sheetTrace.setAttribute('d', sheetD);

    this._vibLen = this._els.cableVib && this._els.cableVib.getTotalLength
      ? this._els.cableVib.getTotalLength()
      : 0;
    this._sndLen = this._els.cableSnd && this._els.cableSnd.getTotalLength
      ? this._els.cableSnd.getTotalLength()
      : 0;

    this._step = 1;
    this._lastT = 0;
    this._stepT0 = 0;
    this._hideSheet();
  },

  _hideSheet() {
    if (!this._els) return;
    if (this._els.sheet) {
      this._els.sheet.style.display = 'none';
      this._els.sheet.setAttribute('opacity', '0');
      this._els.sheet.setAttribute('transform', 'translate(0 0)');
    }
    if (this._els.drawerFront) {
      this._els.drawerFront.setAttribute('transform', 'translate(0 0)');
    }
    if (this._els.drawerShadow) {
      this._els.drawerShadow.setAttribute('opacity', '0');
      this._els.drawerShadow.setAttribute('transform', 'translate(0 0)');
    }
  },

  step(n, api) {
    const target = Math.max(1, Math.min(2, Number(n) || 1));
    const enteringStep2 = target === 2 && this._step !== 2;
    this._step = target;

    if (enteringStep2) {
      this._stepT0 = typeof api.stepStarted === 'number' ? api.stepStarted : this._lastT;
    }

    if (target === 1) {
      this._hideSheet();
    }
  },

  draw(api, t, dt) {
    const el = this._els;
    if (!el) return;
    this._lastT = t;

    const omega = 2.4;
    const phase = omega * t;

    if (el.loadWheel) {
      const deg = (phase * 180 / Math.PI) % 360;
      el.loadWheel.setAttribute('transform', 'rotate(' + deg.toFixed(2) + ' 742 614)');
    }

    const fanCount = el.fanBlades.length;
    for (let i = 0; i < fanCount; i++) {
      const b = el.fanBlades[i];
      if (!b) continue;
      const a = phase + (i * 2 * Math.PI) / fanCount;
      const sinA = Math.sin(a);
      const cosA = Math.cos(a);
      const cy = 614 + sinA * 46;
      const h = 4 + Math.max(0, cosA) * 9;
      b.setAttribute('y', (cy - h * 0.5).toFixed(1));
      b.setAttribute('height', h.toFixed(1));
      b.setAttribute('opacity', (0.28 + Math.max(0, cosA) * 0.72).toFixed(2));
    }

    const barCount = el.rotorBars.length;
    for (let i = 0; i < barCount; i++) {
      const bar = el.rotorBars[i];
      if (!bar) continue;
      const a = phase + (i * 2 * Math.PI) / barCount;
      const sinA = Math.sin(a);
      const cosA = Math.cos(a);
      const y = 614 + sinA * 27;
      bar.setAttribute('y1', y.toFixed(1));
      bar.setAttribute('y2', y.toFixed(1));
      bar.setAttribute('opacity', (cosA > -0.2 ? 0.35 + 0.65 * Math.max(0, cosA) : 0.12).toFixed(2));
    }

    if (el.shaftKeys) {
      const ky = Math.sin(phase) * 6.5;
      const kOp = Math.cos(phase) > -0.15 ? 0.9 : 0.18;
      el.shaftKeys.setAttribute('transform', 'translate(0 ' + ky.toFixed(1) + ')');
      el.shaftKeys.setAttribute('opacity', kOp.toFixed(2));
    }

    const toothCount = el.couplingTeeth.length;
    for (let i = 0; i < toothCount; i++) {
      const th = el.couplingTeeth[i];
      if (!th) continue;
      const a = phase + (i * 2 * Math.PI) / toothCount;
      const y = 614 + Math.sin(a) * 32 - 5;
      const vis = Math.max(0, Math.cos(a));
      th.setAttribute('y', y.toFixed(1));
      th.setAttribute('opacity', (0.22 + vis * 0.78).toFixed(2));
    }

    if (el.accel) {
      const j = Math.sin(t * 23.0) * 0.7 + Math.sin(t * 37.0) * 0.3;
      el.accel.setAttribute('transform', 'translate(0 ' + j.toFixed(2) + ')');
    }

    for (let i = 0; i < el.waves.length; i++) {
      const w = el.waves[i];
      if (!w) continue;
      const wp = (t * 0.72 + i / 3) % 1;
      const dx = -wp * 18;
      const dy = -wp * 8;
      const op = Math.sin(wp * Math.PI) * 0.85;
      w.setAttribute('transform', 'translate(' + dx.toFixed(1) + ' ' + dy.toFixed(1) + ')');
      w.setAttribute('opacity', op.toFixed(2));
    }

    if (el.pulseVib && el.cableVib && this._vibLen > 0) {
      const p1 = (t * 0.42) % 1;
      const pt1 = el.cableVib.getPointAtLength(p1 * this._vibLen);
      el.pulseVib.setAttribute('cx', pt1.x.toFixed(1));
      el.pulseVib.setAttribute('cy', pt1.y.toFixed(1));
    }
    if (el.pulseSnd && el.cableSnd && this._sndLen > 0) {
      const p2 = (t * 0.34 + 0.3) % 1;
      const pt2 = el.cableSnd.getPointAtLength(p2 * this._sndLen);
      el.pulseSnd.setAttribute('cx', pt2.x.toFixed(1));
      el.pulseSnd.setAttribute('cy', pt2.y.toFixed(1));
    }

    const sweepPeriod = 6.2;
    const rawU = (t % sweepPeriod) / sweepPeriod;
    const u = Math.min(1, rawU / 0.96);
    const fadeOut = rawU > 0.96 ? 1 - (rawU - 0.96) / 0.04 : 1;
    const cx = 886 + 302 * u;
    const yV = this._vibY(u);
    const yS = this._sndY(u);

    if (el.vibReveal) el.vibReveal.setAttribute('width', (302 * u).toFixed(1));
    if (el.sndReveal) el.sndReveal.setAttribute('width', (302 * u).toFixed(1));

    if (el.cursorSync) {
      el.cursorSync.setAttribute('x1', cx.toFixed(1));
      el.cursorSync.setAttribute('x2', cx.toFixed(1));
      el.cursorSync.setAttribute('opacity', (0.75 * fadeOut).toFixed(2));
    }
    if (el.cursorVib) {
      el.cursorVib.setAttribute('x1', cx.toFixed(1));
      el.cursorVib.setAttribute('x2', cx.toFixed(1));
      el.cursorVib.setAttribute('opacity', fadeOut.toFixed(2));
    }
    if (el.cursorSnd) {
      el.cursorSnd.setAttribute('x1', cx.toFixed(1));
      el.cursorSnd.setAttribute('x2', cx.toFixed(1));
      el.cursorSnd.setAttribute('opacity', fadeOut.toFixed(2));
    }
    if (el.dotVib) {
      el.dotVib.setAttribute('cx', cx.toFixed(1));
      el.dotVib.setAttribute('cy', yV.toFixed(1));
      el.dotVib.setAttribute('opacity', fadeOut.toFixed(2));
    }
    if (el.dotSnd) {
      el.dotSnd.setAttribute('cx', cx.toFixed(1));
      el.dotSnd.setAttribute('cy', yS.toFixed(1));
      el.dotSnd.setAttribute('opacity', fadeOut.toFixed(2));
    }

    if (el.led) {
      const lp = 0.55 + 0.45 * Math.sin(t * 2.1);
      el.led.setAttribute('opacity', lp.toFixed(2));
    }

    if (this._step === 2 && el.sheet && el.drawerFront) {
      const started = typeof api.stepStarted === 'number' ? api.stepStarted : this._stepT0;
      const localT = Math.max(0, t - started);
      const cycle = 8.4;
      const ct = localT % cycle;

      let drawerDy = 0;
      if (ct < 0.9) {
        drawerDy = 11 * this._easeOutCubic(ct / 0.9);
      } else if (ct < 6.4) {
        drawerDy = 11;
      } else if (ct < 7.3) {
        drawerDy = 11 * (1 - this._easeInOutQuad((ct - 6.4) / 0.9));
      }

      let sheetLift = 0;
      if (ct >= 0.45 && ct < 1.85) {
        sheetLift = this._easeOutCubic((ct - 0.45) / 1.4);
      } else if (ct >= 1.85 && ct < 5.35) {
        sheetLift = 1 + 0.015 * Math.sin((ct - 1.85) * 2.1);
      } else if (ct >= 5.35 && ct < 6.65) {
        sheetLift = 1 - this._easeInOutQuad((ct - 5.35) / 1.3);
      }

      const sheetDy = (1 - sheetLift) * 116;
      const sheetVisible = ct >= 0.35 && ct < 6.75;

      el.drawerFront.setAttribute('transform', 'translate(0 ' + drawerDy.toFixed(1) + ')');
      if (el.drawerShadow) {
        el.drawerShadow.setAttribute('transform', 'translate(0 ' + drawerDy.toFixed(1) + ')');
        el.drawerShadow.setAttribute('opacity', (0.14 * (drawerDy / 11)).toFixed(2));
      }

      if (sheetVisible) {
        el.sheet.style.display = '';
        el.sheet.setAttribute('opacity', '1');
        el.sheet.setAttribute('transform', 'translate(0 ' + sheetDy.toFixed(1) + ')');
        if (el.sheetDot) {
          const su = Math.max(0, Math.min(1, (ct - 1.4) / 4.2));
          const sx = 1370 + 118 * su;
          const sy = this._sheetY(su);
          el.sheetDot.setAttribute('cx', sx.toFixed(1));
          el.sheetDot.setAttribute('cy', sy.toFixed(1));
        }
      } else {
        el.sheet.style.display = 'none';
        el.sheet.setAttribute('opacity', '0');
      }
    } else if (this._step !== 2) {
      this._hideSheet();
    }
  },

  dispose() {
    this._els = null;
  },
});

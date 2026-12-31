Scene.register('decision-handover', {
  stepNum: 0,
  els: null,

  SPEED: 105,
  PERIOD: 880,
  GRID_STEP: 56,
  STYLUS_X: 1485,
  STRIP_LEFT: 350,
  LIVE_BASE_Y: 754,
  SAVED_LEFT: 1106,
  SAVED_WIDTH: 340,
  SAVED_BASE_Y: 560,
  WIN_LEFT: 760,
  WIN_RIGHT: 1100,
  INITIAL_PEAK_X: 1230,
  REPLAY_CYCLE: 3.6,

  ambientWave(u) {
    return (
      8 * Math.sin(u * 0.044) +
      4 * Math.cos(u * 0.095 + 0.6) +
      2 * Math.sin(u * 0.17)
    );
  },

  peakPulse(d) {
    return (
      45 * Math.exp(-(d * d) / 800) -
      7 * Math.exp(-((d + 34) * (d + 34)) / 392)
    );
  },

  sampleWave(u) {
    let wrapped = ((u % this.PERIOD) + this.PERIOD) % this.PERIOD;
    if (wrapped > this.PERIOD / 2) wrapped -= this.PERIOD;
    return this.ambientWave(u) + this.peakPulse(wrapped);
  },

  clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  },

  easeOutCubic(p) {
    const c = 1 - p;
    return 1 - c * c * c;
  },

  easeOutBack(p) {
    const c1 = 1.15;
    const c3 = c1 + 1;
    const q = p - 1;
    return 1 + c3 * q * q * q + c1 * q * q;
  },

  solveIKLeft(sx, sy, tx, ty, L1, L2, ua, fa) {
    const vx = tx - sx;
    const vy = ty - sy;
    const raw = Math.hypot(vx, vy);
    const d = this.clamp(raw, 24, L1 + L2 - 0.5);
    const base = Math.atan2(vy, vx);
    const cosA = this.clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
    const th1 = base + Math.acos(cosA);
    const ex = sx + L1 * Math.cos(th1);
    const ey = sy + L1 * Math.sin(th1);
    const th2 = Math.atan2(ty - ey, tx - ex);
    const r2d = 180 / Math.PI;
    ua.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)}) rotate(${(th1 * r2d).toFixed(2)})`);
    fa.setAttribute('transform', `translate(${ex.toFixed(1)} ${ey.toFixed(1)}) rotate(${(th2 * r2d).toFixed(2)})`);
  },

  solveIKRight(sx, sy, tx, ty, L1, L2, ua, fa) {
    const vx = tx - sx;
    const vy = ty - sy;
    const raw = Math.hypot(vx, vy);
    const d = this.clamp(raw, 24, L1 + L2 - 0.5);
    const base = Math.atan2(vy, vx);
    const cosA = this.clamp((L1 * L1 + d * d - L2 * L2) / (2 * L1 * d), -1, 1);
    const th1 = base - Math.acos(cosA);
    const ex = sx + L1 * Math.cos(th1);
    const ey = sy + L1 * Math.sin(th1);
    const th2 = Math.atan2(ty - ey, tx - ex);
    const r2d = 180 / Math.PI;
    ua.setAttribute('transform', `translate(${sx.toFixed(1)} ${sy.toFixed(1)}) rotate(${((th1 - Math.PI) * r2d).toFixed(2)})`);
    fa.setAttribute('transform', `translate(${ex.toFixed(1)} ${ey.toFixed(1)}) rotate(${((th2 - Math.PI) * r2d).toFixed(2)})`);
  },

  makeEl(tag, attrs) {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const k in attrs) el.setAttribute(k, attrs[k]);
    return el;
  },

  buildRepeated(root) {
    const stripGrid = root.querySelector('#decision-handover-strip-grid');
    if (stripGrid) {
      stripGrid.textContent = '';
      for (let x = this.STRIP_LEFT - this.GRID_STEP; x <= 1630; x += this.GRID_STEP) {
        stripGrid.appendChild(this.makeEl('line', {
          x1: x, y1: 684, x2: x, y2: 786,
          stroke: 'var(--sk-pale-strong)', 'stroke-width': 2
        }));
        stripGrid.appendChild(this.makeEl('circle', {
          cx: x, cy: 690, r: 2.5, fill: 'var(--sk-pale-strong)'
        }));
        stripGrid.appendChild(this.makeEl('circle', {
          cx: x + this.GRID_STEP / 2, cy: 690, r: 2.5, fill: 'var(--sk-pale-strong)'
        }));
        stripGrid.appendChild(this.makeEl('circle', {
          cx: x, cy: 780, r: 2.5, fill: 'var(--sk-pale-strong)'
        }));
        stripGrid.appendChild(this.makeEl('circle', {
          cx: x + this.GRID_STEP / 2, cy: 780, r: 2.5, fill: 'var(--sk-pale-strong)'
        }));
      }
    }

    const savedGrid = root.querySelector('#decision-handover-saved-grid');
    if (savedGrid) {
      savedGrid.textContent = '';
      for (let x = this.SAVED_LEFT + 2; x <= this.SAVED_LEFT + this.SAVED_WIDTH; x += this.GRID_STEP) {
        savedGrid.appendChild(this.makeEl('line', {
          x1: x, y1: 492, x2: x, y2: 590,
          stroke: 'var(--sk-pale-strong)', 'stroke-width': 2
        }));
      }
      for (let x = this.SAVED_LEFT + 14; x < this.SAVED_LEFT + this.SAVED_WIDTH; x += this.GRID_STEP / 2) {
        savedGrid.appendChild(this.makeEl('circle', {
          cx: x, cy: 496, r: 2.5, fill: 'var(--sk-pale-strong)'
        }));
        savedGrid.appendChild(this.makeEl('circle', {
          cx: x, cy: 586, r: 2.5, fill: 'var(--sk-pale-strong)'
        }));
      }
    }

    const exitTicks = root.querySelector('#decision-handover-exit-tape-ticks');
    if (exitTicks) {
      exitTicks.textContent = '';
      for (let x = 86; x <= 386; x += this.GRID_STEP) {
        exitTicks.appendChild(this.makeEl('line', {
          x1: x, y1: 735, x2: x + 28, y2: 735,
          stroke: 'var(--sk-blue-line)', 'stroke-width': 2.5, 'stroke-linecap': 'round'
        }));
        exitTicks.appendChild(this.makeEl('line', {
          x1: x, y1: 708, x2: x, y2: 713,
          stroke: 'var(--sk-pale-border)', 'stroke-width': 2
        }));
        exitTicks.appendChild(this.makeEl('line', {
          x1: x, y1: 757, x2: x, y2: 762,
          stroke: 'var(--sk-pale-border)', 'stroke-width': 2
        }));
      }
    }

    const feedTicks = root.querySelector('#decision-handover-feed-tape-ticks');
    if (feedTicks) {
      feedTicks.textContent = '';
      for (let x = 1590; x <= 1892; x += this.GRID_STEP) {
        feedTicks.appendChild(this.makeEl('circle', {
          cx: x, cy: 710, r: 2.2, fill: 'var(--sk-pale-strong)'
        }));
        feedTicks.appendChild(this.makeEl('circle', {
          cx: x, cy: 760, r: 2.2, fill: 'var(--sk-pale-strong)'
        }));
      }
    }

    const savedWave = root.querySelector('#decision-handover-saved-wave');
    const savedPeak = root.querySelector('#decision-handover-saved-peak');
    if (savedWave && savedPeak) {
      let dAll = '';
      let dPeak = '';
      for (let lx = 0; lx <= this.SAVED_WIDTH; lx += 4) {
        const u = lx - this.SAVED_WIDTH / 2;
        const px = this.SAVED_LEFT + lx;
        const py = this.SAVED_BASE_Y - this.sampleWave(u);
        dAll += (lx === 0 ? 'M' : 'L') + px.toFixed(1) + ' ' + py.toFixed(1);
        if (Math.abs(u) <= 44) {
          dPeak += (dPeak === '' ? 'M' : 'L') + px.toFixed(1) + ' ' + py.toFixed(1);
        }
      }
      savedWave.setAttribute('d', dAll);
      savedPeak.setAttribute('d', dPeak);
    }
  },

  setup(api) {
    const s = api.slide;
    this.stepNum = 0;
    this.buildRepeated(s);
    this.els = {
      stripGrid: s.querySelector('#decision-handover-strip-grid'),
      exitTicks: s.querySelector('#decision-handover-exit-tape-ticks'),
      feedTicks: s.querySelector('#decision-handover-feed-tape-ticks'),
      leftSpool: s.querySelector('#decision-handover-left-spool'),
      rightSpool: s.querySelector('#decision-handover-right-spool'),
      leftRoller: s.querySelector('#decision-handover-left-roller'),
      rightRoller: s.querySelector('#decision-handover-right-roller'),
      liveWave: s.querySelector('#decision-handover-live-wave'),
      livePeak: s.querySelector('#decision-handover-live-peak'),
      livePeakDot: s.querySelector('#decision-handover-live-peak-dot'),
      stylusHead: s.querySelector('#decision-handover-stylus-head'),
      winAccentBg: s.querySelector('#decision-handover-win-accent-bg'),
      winAccentRim: s.querySelector('#decision-handover-win-accent-rim'),
      trayGroup: s.querySelector('#decision-handover-tray-group'),
      cardNumber: s.querySelector('#decision-handover-card-number'),
      cardWindow: s.querySelector('#decision-handover-card-window'),
      cardWave: s.querySelector('#decision-handover-card-wave'),
      cardPeakGlow: s.querySelector('#decision-handover-card-peak-glow'),
      cardPeakDot: s.querySelector('#decision-handover-card-peak-dot'),
      knob1: s.querySelector('#decision-handover-win-knob1'),
      knob2: s.querySelector('#decision-handover-win-knob2'),
      linkNumber: s.querySelector('#decision-handover-link-number'),
      linkWindow: s.querySelector('#decision-handover-link-window'),
      linkWave: s.querySelector('#decision-handover-link-wave'),
      replayCursor: s.querySelector('#decision-handover-replay-cursor'),
      replayDot: s.querySelector('#decision-handover-replay-dot'),
      replayProgress: s.querySelector('#decision-handover-replay-progress'),
      techTorso: s.querySelector('#decision-handover-tech-torso'),
      techHead: s.querySelector('#decision-handover-tech-head'),
      techEye: s.querySelector('#decision-handover-tech-eye'),
      techLid: s.querySelector('#decision-handover-tech-lid'),
      techUA: s.querySelector('#decision-handover-tech-ua'),
      techFA: s.querySelector('#decision-handover-tech-fa'),
      techRearUA: s.querySelector('#decision-handover-tech-rear-ua'),
      techRearFA: s.querySelector('#decision-handover-tech-rear-fa'),
      engTorso: s.querySelector('#decision-handover-eng-torso'),
      engHead: s.querySelector('#decision-handover-eng-head'),
      engEye: s.querySelector('#decision-handover-eng-eye'),
      engLid: s.querySelector('#decision-handover-eng-lid'),
      engUA: s.querySelector('#decision-handover-eng-ua'),
      engFA: s.querySelector('#decision-handover-eng-fa'),
      engRearUA: s.querySelector('#decision-handover-eng-rear-ua'),
      engRearFA: s.querySelector('#decision-handover-eng-rear-fa')
    };
  },

  step(n) {
    this.stepNum = n;
  },

  draw(api, t) {
    const e = this.els;
    if (!e) return;

    const u = Math.max(0, t - (api.stepStarted || 0));
    const step = this.stepNum;

    // 1. Continuous live scroll right -> left (zero jump across steps)
    const u0 = this.STYLUS_X - this.INITIAL_PEAK_X;
    const sScroll = this.SPEED * t;
    const gridShift = -(sScroll % this.GRID_STEP);
    e.stripGrid.setAttribute('transform', `translate(${gridShift.toFixed(1)} 0)`);
    e.exitTicks.setAttribute('transform', `translate(${gridShift.toFixed(1)} 0)`);
    e.feedTicks.setAttribute('transform', `translate(${gridShift.toFixed(1)} 0)`);

    // Rotating spools & rollers synced to linear paper speed
    const spoolDeg = -((sScroll / 46) * (180 / Math.PI)) % 360;
    const rollerDeg = -((sScroll / 11) * (180 / Math.PI)) % 360;
    e.leftSpool.setAttribute('transform', `translate(64 735) rotate(${spoolDeg.toFixed(1)})`);
    e.rightSpool.setAttribute('transform', `translate(1856 735) rotate(${spoolDeg.toFixed(1)})`);
    e.leftRoller.setAttribute('transform', `translate(333 735) rotate(${rollerDeg.toFixed(1)})`);
    e.rightRoller.setAttribute('transform', `translate(1587 735) rotate(${rollerDeg.toFixed(1)})`);

    // 2. Live waveform trace clipped right at stylus (x=1485)
    let dLive = '';
    const sampleStep = 6;
    for (let x = this.STRIP_LEFT; x <= this.STYLUS_X; x += sampleStep) {
      const sampleU = u0 + sScroll + (x - this.STYLUS_X);
      const y = this.LIVE_BASE_Y - this.sampleWave(sampleU);
      dLive += (x === this.STRIP_LEFT ? 'M' : 'L') + x + ' ' + y.toFixed(1);
    }
    const yStylus = this.LIVE_BASE_Y - this.sampleWave(u0 + sScroll);
    dLive += 'L' + this.STYLUS_X + ' ' + yStylus.toFixed(1);
    e.liveWave.setAttribute('d', dLive);
    e.stylusHead.setAttribute('transform', `translate(${this.STYLUS_X} ${yStylus.toFixed(1)})`);

    // Find active peak x nearest center of live strip & draw orange event highlight
    const kNear = Math.round((u0 + sScroll - (this.STYLUS_X - 930)) / this.PERIOD);
    const peakU = kNear * this.PERIOD;
    const peakX = this.STYLUS_X + peakU - (u0 + sScroll);
    let dPeak = '';
    const xStart = Math.max(this.STRIP_LEFT, Math.floor(peakX - 46));
    const xEnd = Math.min(this.STYLUS_X, Math.ceil(peakX + 46));
    if (xEnd > xStart) {
      for (let x = xStart; x <= xEnd; x += 4) {
        const sampleU = u0 + sScroll + (x - this.STYLUS_X);
        const y = this.LIVE_BASE_Y - this.sampleWave(sampleU);
        dPeak += (x === xStart ? 'M' : 'L') + x + ' ' + y.toFixed(1);
      }
      e.livePeak.setAttribute('d', dPeak);
    } else {
      e.livePeak.setAttribute('d', '');
    }

    if (peakX >= this.STRIP_LEFT + 6 && peakX <= this.STYLUS_X) {
      const pyApex = this.LIVE_BASE_Y - this.sampleWave(peakU);
      e.livePeakDot.setAttribute('cx', peakX.toFixed(1));
      e.livePeakDot.setAttribute('cy', pyApex.toFixed(1));
      e.livePeakDot.setAttribute('opacity', '1');
    } else {
      e.livePeakDot.setAttribute('opacity', '0');
    }

    // Window highlight intensity when reading passes inside bracket [760..1100]
    let liveWinStrength = 0;
    if (peakX >= this.WIN_LEFT - 20 && peakX <= this.WIN_RIGHT + 20) {
      const distNorm = Math.abs(peakX - (this.WIN_LEFT + this.WIN_RIGHT) / 2) / 185;
      liveWinStrength = this.clamp(1 - distNorm * distNorm, 0, 1);
    }
    e.winAccentBg.setAttribute('opacity', (liveWinStrength * 0.55).toFixed(2));
    e.winAccentRim.setAttribute('opacity', (liveWinStrength * 0.92).toFixed(2));

    // 3. Hand-over tray position & sequential artifact delivery
    let trayDx = -16;
    const trayDy = Math.sin(t * 1.35) * 2.2;
    let pNum = 0;
    let pWin = 0;
    let pWave = 0;

    if (step === 1) {
      trayDx = -16 + 20 * this.easeOutCubic(this.clamp(u / 3.4, 0, 1));
      pNum = this.clamp((u - 0.15) / 1.05, 0, 1);
      pWin = this.clamp((u - 0.95) / 1.05, 0, 1);
      pWave = this.clamp((u - 1.75) / 1.15, 0, 1);
    } else if (step >= 2) {
      trayDx = 4 + 18 * this.easeOutCubic(this.clamp(u / 1.4, 0, 1));
      pNum = 1;
      pWin = 1;
      pWave = 1;
    }

    e.trayGroup.setAttribute('transform', `translate(${trayDx.toFixed(1)} ${trayDy.toFixed(1)})`);

    const placeArtifact = (el, linkEl, p, liftFromX) => {
      const op = this.clamp(p * 3.0, 0, 1);
      const eased = this.easeOutBack(p);
      const ox = (1 - eased) * liftFromX;
      const oy = (1 - eased) * 140;
      el.setAttribute('opacity', op.toFixed(2));
      el.setAttribute('transform', `translate(${ox.toFixed(1)} ${oy.toFixed(1)})`);
      if (linkEl) {
        const linkOp = step === 1 ? Math.sin(Math.PI * p) * 0.78 : 0;
        linkEl.setAttribute('opacity', linkOp.toFixed(2));
      }
    };

    placeArtifact(e.cardNumber, e.linkNumber, pNum, 180);
    placeArtifact(e.cardWindow, e.linkWindow, pWin, 0);
    placeArtifact(e.cardWave, e.linkWave, pWave, -190);

    // Subtle slider knob calibration as Window settings card arrives
    const kEase = this.easeOutCubic(pWin);
    e.knob1.setAttribute('cx', (790 + 46 * kEase).toFixed(1));
    e.knob2.setAttribute('cx', (960 - 52 * kEase).toFixed(1));

    // 4. Replay cursor retracing saved waveform left -> right in Step 2
    let replayPulse = 0;
    if (step >= 2) {
      const cyc = ((u % this.REPLAY_CYCLE) + this.REPLAY_CYCLE) % this.REPLAY_CYCLE;
      let localX = 0;
      let cOp = 1;
      if (cyc < 2.75) {
        const frac = cyc / 2.75;
        localX = this.SAVED_WIDTH * frac;
        cOp = this.clamp(cyc / 0.18, 0, 1);
      } else if (cyc < 3.15) {
        localX = this.SAVED_WIDTH;
        cOp = 1;
      } else {
        localX = this.SAVED_WIDTH;
        cOp = this.clamp(1 - (cyc - 3.15) / 0.45, 0, 1);
      }
      const savedU = localX - this.SAVED_WIDTH / 2;
      const dotY = this.SAVED_BASE_Y - this.sampleWave(savedU);
      const curX = this.SAVED_LEFT + localX;
      e.replayCursor.setAttribute('transform', `translate(${curX.toFixed(1)} 0)`);
      e.replayCursor.setAttribute('opacity', cOp.toFixed(2));
      e.replayDot.setAttribute('cy', dotY.toFixed(1));
      e.replayProgress.setAttribute('width', localX.toFixed(1));
      e.replayProgress.setAttribute('opacity', (cOp * 0.68).toFixed(2));
      replayPulse = cOp * Math.exp(-(savedU * savedU) / 520);
    } else {
      e.replayCursor.setAttribute('opacity', '0');
      e.replayProgress.setAttribute('opacity', '0');
    }

    // Pulse card "Number" marker dot & soft backing when live peak enters window OR replay crosses peak
    const numHighlight = Math.max(liveWinStrength * (pNum > 0.7 ? 1 : 0), replayPulse);
    e.cardPeakGlow.setAttribute('opacity', (0.35 + 0.65 * numHighlight).toFixed(2));
    e.cardPeakDot.setAttribute('r', (8 + 2.4 * numHighlight).toFixed(2));

    // 5. Independent organic breathing, head gaze, blinking & 2-bone arm IK locked to tray handles
    const techBreath = Math.sin(t * 1.43) * 1.6;
    const engBreath = Math.sin(t * 1.65 + 1.9) * 1.6;
    e.techTorso.setAttribute('transform', `translate(0 ${techBreath.toFixed(1)})`);
    e.engTorso.setAttribute('transform', `translate(0 ${engBreath.toFixed(1)})`);

    const techNod = Math.sin(t * 0.9 + 0.5) * 1.1 + (step >= 1 ? 2.6 : 0.4);
    const engNod = Math.sin(t * 0.85 + 2.3) * 1.1 + (step >= 2 ? -3.2 : -1.2);
    e.techHead.setAttribute('transform', `rotate(${techNod.toFixed(2)} 246 456)`);
    e.engHead.setAttribute('transform', `rotate(${engNod.toFixed(2)} 1674 456)`);

    // Independent natural eye blinks
    const tBlink = (t % 4.7) > 4.56 ? 1 : 0;
    const eBlink = ((t + 2.1) % 5.9) > 5.76 ? 1 : 0;
    e.techEye.setAttribute('opacity', tBlink ? '0' : '1');
    e.techLid.setAttribute('opacity', tBlink ? '1' : '0');
    e.engEye.setAttribute('opacity', eBlink ? '0' : '1');
    e.engLid.setAttribute('opacity', eBlink ? '1' : '0');

    // Front hands grip side handles; rear hands brace tray underside
    const techHandX = 414 + trayDx;
    const techHandY = 598 + trayDy;
    this.solveIKLeft(252, 492 + techBreath, techHandX, techHandY, 112, 108, e.techUA, e.techFA);
    this.solveIKLeft(268, 496 + techBreath, 434 + trayDx, 610 + trayDy, 112, 106, e.techRearUA, e.techRearFA);

    const engHandX = 1506 + trayDx;
    const engHandY = 598 + trayDy;
    this.solveIKRight(1668, 492 + engBreath, engHandX, engHandY, 112, 108, e.engUA, e.engFA);
    this.solveIKRight(1652, 496 + engBreath, 1486 + trayDx, 610 + trayDy, 112, 106, e.engRearUA, e.engRearFA);
  },

  dispose() {
    this.els = null;
  }
});

Scene.register('why-pattern-entropy', {
  setup(api) {
    const NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const $ = (id) => root.querySelector('#why-pattern-entropy-' + id);

    this.stepNum = 1;
    this.corona = $('sun-corona');
    this.rayPulsesGroup = $('ray-pulses');
    this.cablePulsesGroup = $('cable-pulses');
    this.tracePath = $('trace-path');
    this.cursorLine = $('cursor-line');
    this.cursorTop = $('cursor-top');
    this.cursorBot = $('cursor-bot');
    this.windowBand = $('window-band');
    this.sampleDotsGroup = $('sample-dots');
    this.dots = [$('dot-0'), $('dot-1'), $('dot-2')];
    this.patternBarsGroup = $('pattern-bars');
    this.bars = [$('bar-0'), $('bar-1'), $('bar-2')];
    this.barCaps = [$('bar-cap-0'), $('bar-cap-1'), $('bar-cap-2')];
    this.trayWell = $('tray-well');
    this.labelPatternPlate = $('label-pattern-plate');
    this.catBody = $('cat-body');
    this.catTail = $('cat-tail');
    this.otherLed = $('other-led');

    // Screen geometry for the unscaled trace strip
    this.stripX0 = 1162;
    this.stripW = 142;
    this.stripYMid = 697;
    this.stripAmp = 28;

    // Smooth unscaled trace function y(u) in [0, 1]
    // Designed with natural rises, peaks, and troughs (and a clear low-middle-high climb in segment 2)
    this.traceVal = (u) => {
      const a = Math.sin(u * Math.PI * 4.4 - 0.6) * 0.56;
      const b = Math.sin(u * Math.PI * 9.2 + 0.9) * 0.28;
      const c = Math.cos(u * Math.PI * 2.1 - 1.1) * 0.16;
      return a + b + c; // roughly in [-1, 1]
    };

    // Build crisp unscaled trace SVG path once
    if (this.tracePath) {
      const pts = [];
      const steps = 64;
      for (let i = 0; i <= steps; i++) {
        const u = i / steps;
        const x = this.stripX0 + u * this.stripW;
        const y = this.stripYMid - this.traceVal(u) * this.stripAmp;
        pts.push((i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1));
      }
      this.tracePath.setAttribute('d', pts.join(' '));
    }

    // 4 light ray tracks from sun rim to the 4 PV panels
    this.rayTracks = [
      { x0: 1605, y0: 404, x1: 848, y1: 574 },
      { x0: 1610, y0: 412, x1: 652, y1: 618 },
      { x0: 1616, y0: 420, x1: 456, y1: 661 },
      { x0: 1622, y0: 428, x1: 260, y1: 704 },
    ];

    // Create moving light-ray segments (3 per track = 12 elements)
    this.rayPulses = [];
    if (this.rayPulsesGroup) {
      this.rayPulsesGroup.textContent = '';
      for (let r = 0; r < this.rayTracks.length; r++) {
        const tr = this.rayTracks[r];
        const dx = tr.x1 - tr.x0;
        const dy = tr.y1 - tr.y0;
        const len = Math.hypot(dx, dy);
        const ux = dx / len;
        const uy = dy / len;
        for (let k = 0; k < 3; k++) {
          const line = document.createElementNS(NS, 'line');
          line.setAttribute('stroke', 'var(--sk-blue-line)');
          line.setAttribute('stroke-width', '3.5');
          line.setAttribute('stroke-linecap', 'round');
          this.rayPulsesGroup.appendChild(line);
          this.rayPulses.push({
            el: line,
            tr,
            ux,
            uy,
            phase: (k / 3) + (r * 0.17),
            segLen: 52,
          });
        }
      }
    }

    // Cable pulse waypoints from roof entry -> junction box -> Station 1 input
    this.cablePoints = [
      [976, 604],
      [988, 630],
      [1038, 685],
      [1084, 685],
      [1104, 700],
      [1124, 715],
      [1140, 715],
    ];
    this.cablePulses = [];
    if (this.cablePulsesGroup) {
      this.cablePulsesGroup.textContent = '';
      for (let i = 0; i < 3; i++) {
        const c = document.createElementNS(NS, 'circle');
        c.setAttribute('r', '4');
        c.setAttribute('fill', 'var(--sk-blue-mid)');
        c.setAttribute('stroke', 'var(--sk-card)');
        c.setAttribute('stroke-width', '1.8');
        this.cablePulsesGroup.appendChild(c);
        this.cablePulses.push({ el: c, phase: i / 3 });
      }
    }
  },

  step(n, api) {
    this.stepNum = n;
  },

  draw(api, t, dt) {
    const step = this.stepNum || 1;
    const t0 = api.stepStarted || 0;
    const sinceStep = Math.max(0, t - t0);

    // 1. Quiet sun corona rotation
    if (this.corona) {
      const ang = (t * 6.5) % 360;
      this.corona.setAttribute('transform', 'translate(1665 375) rotate(' + ang.toFixed(2) + ')');
    }

    // 2. Light rays traveling steadily from sun to PV panels
    const raySpeed = 0.24;
    for (let i = 0; i < this.rayPulses.length; i++) {
      const p = this.rayPulses[i];
      const prog = (t * raySpeed + p.phase) % 1;
      const tr = p.tr;
      const cx = tr.x0 + (tr.x1 - tr.x0) * prog;
      const cy = tr.y0 + (tr.y1 - tr.y0) * prog;
      const half = p.segLen * 0.5;
      const xA = cx - p.ux * half;
      const yA = cy - p.uy * half;
      const xB = cx + p.ux * half;
      const yB = cy + p.uy * half;

      // Smooth fade at sun exit and panel arrival
      let op = 0.9;
      if (prog < 0.08) op = (prog / 0.08) * 0.9;
      else if (prog > 0.88) op = ((1 - prog) / 0.12) * 0.9;

      p.el.setAttribute('x1', xA.toFixed(1));
      p.el.setAttribute('y1', yA.toFixed(1));
      p.el.setAttribute('x2', xB.toFixed(1));
      p.el.setAttribute('y2', yB.toFixed(1));
      p.el.setAttribute('opacity', op.toFixed(2));
    }

    // 3. Subtle electrical pulses along the DC cable into Station 1
    const cableSpeed = 0.32;
    const pts = this.cablePoints;
    const segCount = pts.length - 1;
    for (let i = 0; i < this.cablePulses.length; i++) {
      const cp = this.cablePulses[i];
      const prog = (t * cableSpeed + cp.phase) % 1;
      const f = prog * segCount;
      const idx = Math.min(segCount - 1, Math.floor(f));
      const frac = f - idx;
      const x = pts[idx][0] + (pts[idx + 1][0] - pts[idx][0]) * frac;
      const y = pts[idx][1] + (pts[idx + 1][1] - pts[idx][1]) * frac;
      let op = 0.95;
      if (prog < 0.1) op = prog / 0.1;
      else if (prog > 0.9) op = (1 - prog) / 0.1;
      cp.el.setAttribute('cx', x.toFixed(1));
      cp.el.setAttribute('cy', y.toFixed(1));
      cp.el.setAttribute('opacity', op.toFixed(2));
    }

    // 4. Unscaled cursor traversal:
    // Step 1: sweeps steadily across segment 1 [0.08, 0.48].
    // Step 2: continues seamlessly from exact Step-1 position into segment 2 and across [0.08, 0.92].
    const cursorSpeed = 0.085;
    let u;
    let cursorOp = 1;
    if (step === 1) {
      const cycle = (t * cursorSpeed) % 0.40;
      u = 0.08 + cycle;
      if (cycle < 0.025) cursorOp = cycle / 0.025;
      else if (cycle > 0.375) cursorOp = (0.40 - cycle) / 0.025;
    } else {
      // Seamless handoff if stepped normally; if jumped straight to Step 2 at t0=0, start in segment 2
      const uStart = t0 > 0.01 ? (0.08 + ((t0 * cursorSpeed) % 0.40)) : 0.58;
      const raw = (uStart - 0.08) + sinceStep * cursorSpeed;
      const cycle = raw % 0.84;
      u = 0.08 + cycle;
      if (cycle < 0.025) cursorOp = cycle / 0.025;
      else if (cycle > 0.815) cursorOp = (0.84 - cycle) / 0.025;
    }

    const cx = this.stripX0 + u * this.stripW;
    if (this.cursorLine) {
      this.cursorLine.setAttribute('x1', cx.toFixed(1));
      this.cursorLine.setAttribute('x2', cx.toFixed(1));
      this.cursorLine.setAttribute('opacity', cursorOp.toFixed(2));
    }
    if (this.cursorTop) {
      this.cursorTop.setAttribute('points', (cx - 5).toFixed(1) + ',652 ' + (cx + 5).toFixed(1) + ',652 ' + cx.toFixed(1) + ',659');
      this.cursorTop.setAttribute('opacity', cursorOp.toFixed(2));
    }
    if (this.cursorBot) {
      this.cursorBot.setAttribute('points', (cx - 5).toFixed(1) + ',742 ' + (cx + 5).toFixed(1) + ',742 ' + cx.toFixed(1) + ',735');
      this.cursorBot.setAttribute('opacity', cursorOp.toFixed(2));
    }

    // 5. Step 2 local 3-sample pattern window & Pattern measure low/middle/high bars
    // Strictly invisible in Step 1
    const step2Reveal = step >= 2 ? Math.min(1, sinceStep / 0.45) : 0;
    const ease2 = step2Reveal * step2Reveal * (3 - 2 * step2Reveal);

    if (this.windowBand) {
      const bandW = 24;
      this.windowBand.setAttribute('x', (cx - bandW * 0.5).toFixed(1));
      this.windowBand.setAttribute('width', bandW.toFixed(1));
      this.windowBand.setAttribute('opacity', (ease2 * cursorOp * 0.85).toFixed(2));
    }

    if (this.sampleDotsGroup) {
      this.sampleDotsGroup.setAttribute('opacity', (ease2 * cursorOp).toFixed(2));
    }
    if (this.patternBarsGroup) {
      this.patternBarsGroup.setAttribute('opacity', ease2.toFixed(2));
    }

    if (this.trayWell) {
      this.trayWell.setAttribute('stroke', step >= 2 ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
    }
    if (this.labelPatternPlate) {
      this.labelPatternPlate.setAttribute('stroke', step >= 2 ? 'var(--sk-accent)' : 'var(--sk-pale-border)');
    }

    if (step >= 2) {
      const du = 0.055;
      const sampleUs = [
        Math.max(0.02, Math.min(0.98, u - du)),
        Math.max(0.02, Math.min(0.98, u)),
        Math.max(0.02, Math.min(0.98, u + du)),
      ];
      const vals = sampleUs.map((su) => this.traceVal(su));

      // Position 3 sample dots on the curve
      for (let i = 0; i < 3; i++) {
        const dx = this.stripX0 + sampleUs[i] * this.stripW;
        const dy = this.stripYMid - vals[i] * this.stripAmp;
        if (this.dots[i]) {
          this.dots[i].setAttribute('cx', dx.toFixed(1));
          this.dots[i].setAttribute('cy', dy.toFixed(1));
        }
      }

      // Rank the 3 neighbouring samples into low, middle, high (ordinal pattern)
      const order = [0, 1, 2].sort((a, b) => vals[a] - vals[b]);
      const ranks = [0, 0, 0];
      ranks[order[0]] = 0; // low
      ranks[order[1]] = 1; // middle
      ranks[order[2]] = 2; // high

      // Map ordinal rank + gentle continuous value blend to bar heights inside tray
      const rankHeights = [24, 48, 72];
      const barBaseY = 758;
      const barXs = [1357, 1387, 1417];

      for (let i = 0; i < 3; i++) {
        const r = ranks[i];
        const h = rankHeights[r] * ease2;
        const y = barBaseY - h;
        const bar = this.bars[i];
        const cap = this.barCaps[i];
        if (bar) {
          bar.setAttribute('y', y.toFixed(1));
          bar.setAttribute('height', Math.max(2, h).toFixed(1));
          bar.setAttribute('fill', r === 2 ? 'var(--sk-accent)' : 'var(--sk-accent-soft)');
          bar.setAttribute('stroke', r === 2 ? 'var(--sk-navy)' : 'var(--sk-accent)');
        }
        if (cap) {
          cap.setAttribute('x1', barXs[i]);
          cap.setAttribute('x2', barXs[i] + 18);
          cap.setAttribute('y1', y.toFixed(1));
          cap.setAttribute('y2', y.toFixed(1));
          cap.setAttribute('stroke', r === 2 ? 'var(--sk-navy)' : 'var(--sk-accent)');
        }
      }
    }

    // 6. Quiet natural movement: sleeping cat breathing & gentle tail sway
    if (this.catBody) {
      const breath = Math.sin(t * 1.75);
      const sy = 1 + breath * 0.045;
      const sx = 1 - breath * 0.015;
      this.catBody.setAttribute('transform', 'translate(46 0) scale(' + sx.toFixed(4) + ' ' + sy.toFixed(4) + ')');
    }
    if (this.catTail) {
      const sway = Math.sin(t * 1.05 + 0.8) * 5.5;
      this.catTail.setAttribute('transform', 'translate(86 -10) rotate(' + sway.toFixed(2) + ')');
    }

    // 7. Subtle steady indicator pulse on closed 'Other processing' box
    if (this.otherLed) {
      const ledOp = 0.65 + 0.35 * Math.sin(t * 2.4);
      this.otherLed.setAttribute('opacity', ledOp.toFixed(2));
    }
  },

  dispose() {
    this.rayPulses = [];
    this.cablePulses = [];
  },
});

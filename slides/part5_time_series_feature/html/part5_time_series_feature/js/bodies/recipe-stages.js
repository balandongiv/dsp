Scene.register('recipe-stages', {
  setup(api) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const q = (id) => api.slide.querySelector('#recipe-stages-' + id);

    this.stepNum = 1;
    this.el = {
      pot: q('pot'),
      potLid: q('pot-lid'),
      bubblesGroup: q('bubbles'),
      steamLayer: q('steam-layer'),
      clockHand: q('clock-hand'),
      dogBody: q('dog-body'),
      curtain: q('curtain'),
      curtainBody: q('curtain-body'),
      curtainFold1: q('curtain-fold1'),
      curtainFold2: q('curtain-fold2'),
      curtainHem: q('curtain-hem'),
      breeze: [q('breeze-1'), q('breeze-2'), q('breeze-3')],
      ladle: q('ladle'),
      herb1: q('herb-1'),
      herb2: q('herb-2'),
      embers: q('embers'),
      flames: [
        q('flame-1'), q('flame-2'), q('flame-3'), q('flame-4'), q('flame-5')
      ],
      flameCores: [
        q('flame-core-1'), q('flame-core-2'), q('flame-core-3')
      ],
      plateHeat: q('plate-heat'),
      plateHold: q('plate-hold'),
      plateCool: q('plate-cool'),
      arm: q('arm'),
      sleevePath: q('sleeve-path'),
      sleeveSeam: q('sleeve-seam'),
      sleeveCuff: q('sleeve-cuff'),
      forearmOutline: q('forearm-outline'),
      forearmFill: q('forearm-fill'),
      armHand: q('arm-hand')
    };

    // Station resting coordinates (pot base center)
    this.stations = {
      heat: { x: 380, y: 612 },
      hold: { x: 960, y: 628 },
      cool: { x: 1520, y: 616 }
    };

    // Build boiling bubbles inside pot rim (reused every frame)
    this.bubbles = [];
    const bubbleSpecs = [
      { x: -62, r: 6.5, speed: 1.55, phase: 0.00 },
      { x: -44, r: 5.0, speed: 1.85, phase: 0.32 },
      { x: -28, r: 7.5, speed: 1.40, phase: 0.61 },
      { x: -12, r: 5.5, speed: 1.95, phase: 0.14 },
      { x:   6, r: 8.0, speed: 1.50, phase: 0.78 },
      { x:  22, r: 5.0, speed: 1.75, phase: 0.45 },
      { x:  38, r: 6.8, speed: 1.62, phase: 0.22 },
      { x:  56, r: 5.2, speed: 1.88, phase: 0.88 },
      { x: -52, r: 4.5, speed: 2.05, phase: 0.53 },
      { x:  46, r: 4.8, speed: 2.00, phase: 0.09 }
    ];
    if (this.el.bubblesGroup) {
      this.el.bubblesGroup.replaceChildren();
      for (let i = 0; i < bubbleSpecs.length; i++) {
        const s = bubbleSpecs[i];
        const c = document.createElementNS(svgNS, 'circle');
        c.setAttribute('cx', String(s.x));
        c.setAttribute('cy', '-98');
        c.setAttribute('r', String(s.r));
        c.setAttribute('fill', 'var(--sk-card)');
        c.setAttribute('stroke', 'var(--sk-navy)');
        c.setAttribute('stroke-width', '2.4');
        c.setAttribute('opacity', '0');
        this.el.bubblesGroup.appendChild(c);
        this.bubbles.push({ node: c, ...s });
      }
    }

    // Build steam elements:
    // - 6 thick billowing puffs (active during Heat)
    // - 4 smooth wavy steam ribbons (active during Hold & fading during Cool)
    this.puffs = [];
    this.ribbons = [];
    if (this.el.steamLayer) {
      this.el.steamLayer.replaceChildren();

      const puffSpecs = [
        { ox: -48, phase: 0.00, r: 16, drift: -14 },
        { ox: -18, phase: 0.17, r: 19, drift: -5 },
        { ox:  14, phase: 0.34, r: 18, drift:  6 },
        { ox:  46, phase: 0.51, r: 15, drift:  15 },
        { ox: -30, phase: 0.68, r: 17, drift: -9 },
        { ox:  28, phase: 0.85, r: 17, drift:  10 }
      ];
      for (let i = 0; i < puffSpecs.length; i++) {
        const s = puffSpecs[i];
        const g = document.createElementNS(svgNS, 'g');
        const c1 = document.createElementNS(svgNS, 'circle');
        c1.setAttribute('cx', '0');
        c1.setAttribute('cy', '0');
        c1.setAttribute('r', String(s.r));
        c1.setAttribute('fill', 'var(--sk-pale)');
        c1.setAttribute('stroke', 'var(--sk-blue-line)');
        c1.setAttribute('stroke-width', '2.6');
        const c2 = document.createElementNS(svgNS, 'circle');
        c2.setAttribute('cx', String(s.r * 0.6));
        c2.setAttribute('cy', String(s.r * 0.25));
        c2.setAttribute('r', String(s.r * 0.72));
        c2.setAttribute('fill', 'var(--sk-pale)');
        c2.setAttribute('stroke', 'var(--sk-blue-line)');
        c2.setAttribute('stroke-width', '2.2');
        g.appendChild(c2);
        g.appendChild(c1);
        g.setAttribute('opacity', '0');
        this.el.steamLayer.appendChild(g);
        this.puffs.push({ node: g, ...s });
      }

      const ribbonSpecs = [
        { ox: -46, phase: 0.00, height: 112 },
        { ox: -15, phase: 0.28, height: 126 },
        { ox:  16, phase: 0.56, height: 120 },
        { ox:  46, phase: 0.82, height: 108 }
      ];
      for (let i = 0; i < ribbonSpecs.length; i++) {
        const s = ribbonSpecs[i];
        const p = document.createElementNS(svgNS, 'path');
        p.setAttribute('fill', 'none');
        p.setAttribute('stroke', 'var(--sk-blue-line)');
        p.setAttribute('stroke-width', '3.6');
        p.setAttribute('stroke-linecap', 'round');
        p.setAttribute('opacity', '0');
        this.el.steamLayer.appendChild(p);
        this.ribbons.push({ node: p, ...s });
      }
    }
  },

  step(n, api) {
    this.stepNum = n;
  },

  // Smooth cubic ease in-out
  _ease(u) {
    const x = Math.max(0, Math.min(1, u));
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  },

  // Compute pot state, arm state, and phase weights deterministically from (stepNum, t, stepStarted)
  _computeRouteState(t, stepStarted) {
    const S = this.stations;
    const u = Math.max(0, t - stepStarted);

    // Helper for a transfer segment between two stations
    // Returns { potX, potY, armAlpha, armReach, carrying, phase }
    const makeTransfer = (from, to, p) => {
      // p in [0..1]:
      // 0.00..0.22: arm reaches down to 'from' pot
      // 0.22..0.78: arm lifts pot in gentle arc and carries to 'to'
      // 0.78..1.00: arm releases pot and retracts upward
      let potX = from.x;
      let potY = from.y;
      let handX = from.x;
      let handY = from.y - 134;
      let armAlpha = 1;
      let carrying = false;

      if (p < 0.22) {
        const k = this._ease(p / 0.22);
        handX = 962 + (from.x - 962) * k;
        handY = 250 + ((from.y - 134) - 250) * k;
        armAlpha = Math.min(1, p / 0.08);
      } else if (p < 0.78) {
        carrying = true;
        const k = this._ease((p - 0.22) / 0.56);
        const arcLift = Math.sin(Math.PI * k) * 58;
        potX = from.x + (to.x - from.x) * k;
        potY = from.y + (to.y - from.y) * k - arcLift;
        handX = potX;
        handY = potY - 134;
        armAlpha = 1;
      } else {
        const k = this._ease((p - 0.78) / 0.22);
        potX = to.x;
        potY = to.y;
        handX = to.x + (962 - to.x) * k;
        handY = (to.y - 134) + (250 - (to.y - 134)) * k;
        armAlpha = Math.max(0, 1 - (p - 0.88) / 0.12);
      }
      return { potX, potY, handX, handY, armAlpha, carrying };
    };

    let potX = S.heat.x;
    let potY = S.heat.y;
    let handX = 962;
    let handY = 250;
    let armAlpha = 0;
    let activePhase = 'heat'; // 'heat' | 'hold' | 'cool' | 'moving'
    let heatW = 0;
    let holdW = 0;
    let coolW = 0;
    let coolDecay = 1;

    if (this.stepNum <= 1) {
      // Step 1: Heat (0..4.0) -> Carry (4.0..5.8) -> Hold (5.8..9.8) -> Carry (9.8..11.6) -> Cool (11.6..inf)
      if (u < 4.0) {
        potX = S.heat.x;
        potY = S.heat.y;
        activePhase = 'heat';
        heatW = 1;
      } else if (u < 5.8) {
        const p = (u - 4.0) / 1.8;
        const tr = makeTransfer(S.heat, S.hold, p);
        potX = tr.potX; potY = tr.potY; handX = tr.handX; handY = tr.handY; armAlpha = tr.armAlpha;
        activePhase = p < 0.5 ? 'heat' : 'hold';
        const blend = this._ease(Math.max(0, Math.min(1, (p - 0.22) / 0.56)));
        heatW = 1 - blend;
        holdW = blend;
      } else if (u < 9.8) {
        potX = S.hold.x;
        potY = S.hold.y;
        activePhase = 'hold';
        holdW = 1;
      } else if (u < 11.6) {
        const p = (u - 9.8) / 1.8;
        const tr = makeTransfer(S.hold, S.cool, p);
        potX = tr.potX; potY = tr.potY; handX = tr.handX; handY = tr.handY; armAlpha = tr.armAlpha;
        activePhase = p < 0.5 ? 'hold' : 'cool';
        const blend = this._ease(Math.max(0, Math.min(1, (p - 0.22) / 0.56)));
        holdW = 1 - blend;
        coolW = blend;
        coolDecay = 1;
      } else {
        potX = S.cool.x;
        potY = S.cool.y;
        activePhase = 'cool';
        coolW = 1;
        const coolTime = u - 11.6;
        // Gradually thins and weakens, leaving a subtle lingering wisp
        coolDecay = Math.max(0.14, 1 - coolTime * 0.19);
      }
    } else {
      // Step 2: Continuous loop starting smoothly from Cool -> Heat -> Hold -> Cool -> ...
      const cycle = 16.8;
      const c = u % cycle;

      if (c < 1.8) {
        // Carry Cool -> Heat
        const p = c / 1.8;
        const tr = makeTransfer(S.cool, S.heat, p);
        potX = tr.potX; potY = tr.potY; handX = tr.handX; handY = tr.handY; armAlpha = tr.armAlpha;
        activePhase = p < 0.5 ? 'cool' : 'heat';
        const blend = this._ease(Math.max(0, Math.min(1, (p - 0.22) / 0.56)));
        coolW = (1 - blend) * 0.25;
        heatW = blend;
      } else if (c < 5.6) {
        // Stay at Heat
        potX = S.heat.x;
        potY = S.heat.y;
        activePhase = 'heat';
        heatW = 1;
      } else if (c < 7.4) {
        // Carry Heat -> Hold
        const p = (c - 5.6) / 1.8;
        const tr = makeTransfer(S.heat, S.hold, p);
        potX = tr.potX; potY = tr.potY; handX = tr.handX; handY = tr.handY; armAlpha = tr.armAlpha;
        activePhase = p < 0.5 ? 'heat' : 'hold';
        const blend = this._ease(Math.max(0, Math.min(1, (p - 0.22) / 0.56)));
        heatW = 1 - blend;
        holdW = blend;
      } else if (c < 11.2) {
        // Stay at Hold
        potX = S.hold.x;
        potY = S.hold.y;
        activePhase = 'hold';
        holdW = 1;
      } else if (c < 13.0) {
        // Carry Hold -> Cool
        const p = (c - 11.2) / 1.8;
        const tr = makeTransfer(S.hold, S.cool, p);
        potX = tr.potX; potY = tr.potY; handX = tr.handX; handY = tr.handY; armAlpha = tr.armAlpha;
        activePhase = p < 0.5 ? 'hold' : 'cool';
        const blend = this._ease(Math.max(0, Math.min(1, (p - 0.22) / 0.56)));
        holdW = 1 - blend;
        coolW = blend;
        coolDecay = 1;
      } else {
        // Stay at Cool (13.0..16.8)
        potX = S.cool.x;
        potY = S.cool.y;
        activePhase = 'cool';
        coolW = 1;
        const coolTime = c - 13.0;
        coolDecay = Math.max(0.16, 1 - coolTime * 0.22);
      }
    }

    return { potX, potY, handX, handY, armAlpha, activePhase, heatW, holdW, coolW, coolDecay };
  },

  draw(api, t, dt) {
    const el = this.el;
    if (!el || !el.pot) return;

    const st = this._computeRouteState(t, api.stepStarted || 0);

    // 1. Update Pot position & boiling lid rattle
    el.pot.setAttribute('transform', `translate(${st.potX.toFixed(1)} ${st.potY.toFixed(1)})`);
    if (el.potLid) {
      const rattle = st.heatW;
      const lidLift = rattle * (3.5 + Math.abs(Math.sin(t * 15.5)) * 4.5);
      const lidTilt = rattle * (-3.2 + Math.sin(t * 19.2) * 2.4);
      el.potLid.setAttribute('transform', `translate(0 ${(-lidLift).toFixed(2)}) rotate(${lidTilt.toFixed(2)})`);
    }

    // 2. Update Arm in a sleeve (anchor at top-center 962, 236; elbow stays clear of p1 & Remember)
    if (el.arm) {
      el.arm.setAttribute('opacity', st.armAlpha.toFixed(3));
      if (st.armAlpha > 0.01) {
        const sx = 962;
        const sy = 236;
        const hx = st.handX;
        const hy = st.handY;
        // Keep upper arm inside the clear gap (x 904..1018) down to elbow (y >= 428)
        const ex = sx + (hx - sx) * 0.095;
        const ey = Math.max(295, Math.min(448, sy + (hy - sy) * 0.62));
        const dx = ex - sx;
        const dy = ey - sy;
        const len = Math.hypot(dx, dy) || 1;
        const nx = -dy / len;
        const ny = dx / len;
        const wTop = 18;
        const wBot = 15;

        const dSleeve = `M${(sx + nx * wTop).toFixed(1)} ${(sy + ny * wTop).toFixed(1)} ` +
          `L${(sx - nx * wTop).toFixed(1)} ${(sy - ny * wTop).toFixed(1)} ` +
          `L${(ex - nx * wBot).toFixed(1)} ${(ey - ny * wBot).toFixed(1)} ` +
          `L${(ex + nx * wBot).toFixed(1)} ${(ey + ny * wBot).toFixed(1)} Z`;
        el.sleevePath.setAttribute('d', dSleeve);
        el.sleeveSeam.setAttribute('d', `M${sx} ${sy + 6} L${ex.toFixed(1)} ${ey.toFixed(1)}`);

        const ang = Math.atan2(dy, dx) * 180 / Math.PI - 90;
        el.sleeveCuff.setAttribute('x', (ex - 19).toFixed(1));
        el.sleeveCuff.setAttribute('y', (ey - 9).toFixed(1));
        el.sleeveCuff.setAttribute('transform', `rotate(${ang.toFixed(1)} ${ex.toFixed(1)} ${ey.toFixed(1)})`);

        el.forearmOutline.setAttribute('x1', ex.toFixed(1));
        el.forearmOutline.setAttribute('y1', ey.toFixed(1));
        el.forearmOutline.setAttribute('x2', hx.toFixed(1));
        el.forearmOutline.setAttribute('y2', hy.toFixed(1));
        el.forearmFill.setAttribute('x1', ex.toFixed(1));
        el.forearmFill.setAttribute('y1', ey.toFixed(1));
        el.forearmFill.setAttribute('x2', hx.toFixed(1));
        el.forearmFill.setAttribute('y2', hy.toFixed(1));

        el.armHand.setAttribute('transform', `translate(${hx.toFixed(1)} ${hy.toFixed(1)})`);
      }
    }

    // 3. Update Boiling Bubbles (only visible when heating)
    for (let i = 0; i < this.bubbles.length; i++) {
      const b = this.bubbles[i];
      if (st.heatW < 0.04) {
        b.node.setAttribute('opacity', '0');
        continue;
      }
      const p = (t * b.speed + b.phase) % 1;
      const by = -98 - p * 36;
      const bx = b.x + Math.sin(p * Math.PI * 2 + i) * 4;
      const r = b.r * (0.55 + p * 0.65);
      const op = st.heatW * Math.sin(p * Math.PI);
      b.node.setAttribute('cx', bx.toFixed(1));
      b.node.setAttribute('cy', by.toFixed(1));
      b.node.setAttribute('r', r.toFixed(2));
      b.node.setAttribute('opacity', op.toFixed(3));
    }

    // 4. Update Steam:
    //    - Heat: quick, thick billowing puffs
    //    - Hold: even, steady, calm vertical ribbons
    //    - Cool: thinner, breeze-tilted ribbons that weaken gradually
    const steamBaseX = st.potX;
    const steamBaseY = st.potY - 122;

    // 4a. Quick thick puffs during Heat
    for (let i = 0; i < this.puffs.length; i++) {
      const pf = this.puffs[i];
      if (st.heatW < 0.03) {
        pf.node.setAttribute('opacity', '0');
        continue;
      }
      const p = (t * 0.95 + pf.phase) % 1;
      const px = steamBaseX + pf.ox + pf.drift * p + Math.sin(p * 7 + i) * 6;
      const py = steamBaseY - 6 - p * 112;
      const sc = 0.52 + p * 0.78;
      const op = st.heatW * Math.sin(p * Math.PI) * 0.92;
      pf.node.setAttribute('transform', `translate(${px.toFixed(1)} ${py.toFixed(1)}) scale(${sc.toFixed(2)})`);
      pf.node.setAttribute('opacity', op.toFixed(3));
    }

    // 4b. Steady ribbons (Hold) and thinning breeze-drifted wisps (Cool)
    const ribbonVis = Math.max(st.holdW, st.coolW * st.coolDecay);
    const coolFrac = st.coolW / (st.holdW + st.coolW + 0.001);
    for (let i = 0; i < this.ribbons.length; i++) {
      const rb = this.ribbons[i];
      if (ribbonVis < 0.03) {
        rb.node.setAttribute('opacity', '0');
        continue;
      }
      const speed = 0.42 - coolFrac * 0.14;
      const phase = t * speed * Math.PI * 2 + rb.phase * Math.PI * 2;
      const h = rb.height * (1 - coolFrac * (1 - st.coolDecay) * 0.55);
      const bx = steamBaseX + rb.ox;
      const by = steamBaseY - 4;
      // In Cool phase, window breeze gently bends steam leftward
      const windLean = -coolFrac * 34;
      const sway1 = Math.sin(phase) * (8 - coolFrac * 2);
      const sway2 = Math.cos(phase * 0.9 + 1) * (10 - coolFrac * 2);

      const d = `M${bx.toFixed(1)} ${by.toFixed(1)} ` +
        `C${(bx + sway1 + windLean * 0.25).toFixed(1)} ${(by - h * 0.33).toFixed(1)} ` +
        `${(bx - sway2 + windLean * 0.65).toFixed(1)} ${(by - h * 0.68).toFixed(1)} ` +
        `${(bx + sway1 * 0.7 + windLean).toFixed(1)} ${(by - h).toFixed(1)}`;
      rb.node.setAttribute('d', d);
      const sw = 4.2 * st.holdW + (2.6 * st.coolDecay + 0.8) * st.coolW;
      rb.node.setAttribute('stroke-width', Math.max(1.5, sw).toFixed(2));
      const op = (st.holdW * 0.78) + (st.coolW * st.coolDecay * 0.62);
      rb.node.setAttribute('opacity', op.toFixed(3));
    }

    // 5. Stove flames flickering organically (always alive, slightly livelier when heating)
    const flameBoost = 1 + st.heatW * 0.18;
    const flameAnchors = [312, 348, 382, 414, 444];
    for (let i = 0; i < el.flames.length; i++) {
      const f = el.flames[i];
      if (!f) continue;
      const sy = (0.86 + Math.sin(t * (7.2 + i * 1.1) + i * 1.7) * 0.16) * flameBoost;
      const sk = Math.sin(t * (5.4 + i * 0.9) + i * 2.1) * 5.5;
      const ax = flameAnchors[i];
      f.setAttribute('transform', `translate(${ax} 610) skewX(${sk.toFixed(1)}) scale(1 ${sy.toFixed(2)}) translate(${-ax} -610)`);
    }
    const coreAnchors = [350, 384, 415];
    for (let i = 0; i < el.flameCores.length; i++) {
      const fc = el.flameCores[i];
      if (!fc) continue;
      const sy = (0.82 + Math.cos(t * (8.5 + i * 1.3) + i) * 0.18) * flameBoost;
      const ax = coreAnchors[i];
      fc.setAttribute('transform', `translate(${ax} 610) scale(1 ${sy.toFixed(2)}) translate(${-ax} -610)`);
    }
    if (el.embers) {
      const emberOp = 0.85 + Math.sin(t * 4.2) * 0.15;
      el.embers.setAttribute('opacity', emberOp.toFixed(2));
    }

    // 6. Quiet continuous movements:
    // 6a. Wall clock single hand turns steadily (1 full turn per 24s)
    if (el.clockHand) {
      const deg = (t * 15) % 360;
      el.clockHand.setAttribute('transform', `rotate(${deg.toFixed(1)} 678 454)`);
    }

    // 6b. Sleeping dog calm rhythmic breathing
    if (el.dogBody) {
      const breath = 1 + Math.sin(t * 1.55) * 0.042;
      el.dogBody.setAttribute('transform', `translate(676 786) scale(1 ${breath.toFixed(3)}) translate(-676 -786)`);
    }

    // 6c. Open-window curtain billowing & cool breeze flowing inward
    if (el.curtainBody) {
      const sway = Math.sin(t * 1.35) * 11 + Math.sin(t * 2.4) * 3.5;
      const billow = -10 - sway;
      el.curtainBody.setAttribute('d',
        `M1664 448 H1754 C${(1762 + billow * 0.3).toFixed(1)} 504 ${(1766 + billow * 0.6).toFixed(1)} 566 ${(1756 + billow * 0.8).toFixed(1)} 626 ` +
        `C${(1736 + billow * 0.8).toFixed(1)} 620 ${(1716 + billow * 0.85).toFixed(1)} 630 ${(1696 + billow * 0.9).toFixed(1)} 624 ` +
        `C${(1678 + billow * 0.95).toFixed(1)} 618 ${(1662 + billow).toFixed(1)} 628 ${(1648 + billow).toFixed(1)} 620 ` +
        `C${(1660 + billow * 0.6).toFixed(1)} 564 ${(1664 + billow * 0.25).toFixed(1)} 506 1664 448 Z`
      );
      el.curtainFold1.setAttribute('d',
        `M1692 448 C${(1690 + billow * 0.35).toFixed(1)} 508 ${(1686 + billow * 0.7).toFixed(1)} 566 ${(1676 + billow * 0.95).toFixed(1)} 622`
      );
      el.curtainFold2.setAttribute('d',
        `M1722 448 C${(1724 + billow * 0.3).toFixed(1)} 508 ${(1726 + billow * 0.65).toFixed(1)} 566 ${(1718 + billow * 0.85).toFixed(1)} 624`
      );
      el.curtainHem.setAttribute('d',
        `M${(1652 + billow * 0.92).toFixed(1)} 604 C${(1676 + billow * 0.9).toFixed(1)} 610 ${(1716 + billow * 0.85).toFixed(1)} 604 ${(1756 + billow * 0.78).toFixed(1)} 608`
      );
    }

    for (let i = 0; i < el.breeze.length; i++) {
      const br = el.breeze[i];
      if (!br) continue;
      const p = (t * 0.38 + i * 0.33) % 1;
      const shiftX = -p * 52;
      const op = Math.sin(p * Math.PI) * 0.42;
      br.setAttribute('transform', `translate(${shiftX.toFixed(1)} 0)`);
      br.setAttribute('opacity', op.toFixed(3));
    }

    // 6d. Gentle independent sway on hanging ladle and herb bundles
    if (el.ladle) {
      const a = Math.sin(t * 1.15 + 0.4) * 2.2;
      el.ladle.setAttribute('transform', `rotate(${a.toFixed(2)} 1178 524)`);
    }
    if (el.herb1) {
      const a = Math.sin(t * 1.45 + 1.2) * 3.4;
      el.herb1.setAttribute('transform', `rotate(${a.toFixed(2)} 1226 524)`);
    }
    if (el.herb2) {
      const a = Math.sin(t * 1.65 + 2.5) * 3.8;
      el.herb2.setAttribute('transform', `rotate(${a.toFixed(2)} 1266 524)`);
    }

    // 7. Highlight active station label plate
    if (el.plateHeat) {
      el.plateHeat.setAttribute('stroke', st.activePhase === 'heat' ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
      el.plateHeat.setAttribute('stroke-width', st.activePhase === 'heat' ? '4.5' : '3');
    }
    if (el.plateHold) {
      el.plateHold.setAttribute('stroke', st.activePhase === 'hold' ? 'var(--sk-navy)' : 'var(--sk-blue-line)');
      el.plateHold.setAttribute('stroke-width', st.activePhase === 'hold' ? '4.5' : '3');
    }
    if (el.plateCool) {
      el.plateCool.setAttribute('stroke', st.activePhase === 'cool' ? 'var(--sk-navy)' : 'var(--sk-blue-line)');
      el.plateCool.setAttribute('stroke-width', st.activePhase === 'cool' ? '4.5' : '3');
    }
  },

  dispose() {
    this.el = null;
    this.bubbles = [];
    this.puffs = [];
    this.ribbons = [];
  }
});

Scene.register('why-centre', {
  _refs: null,
  _step: 1,
  _prevStep: 1,

  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector(`#why-centre-${id}`);

    const minorTicksGroup = q('clock-ticks-minor');
    if (minorTicksGroup && minorTicksGroup.childElementCount === 0) {
      const ns = 'http://www.w3.org/2000/svg';
      const cx = 1176;
      const cy = 376;
      for (let i = 0; i < 60; i++) {
        if (i % 5 === 0) continue;
        const rad = ((i * 6 - 90) * Math.PI) / 180;
        const x1 = cx + Math.cos(rad) * 77;
        const y1 = cy + Math.sin(rad) * 77;
        const x2 = cx + Math.cos(rad) * 84;
        const y2 = cy + Math.sin(rad) * 84;
        const line = document.createElementNS(ns, 'line');
        line.setAttribute('x1', x1.toFixed(1));
        line.setAttribute('y1', y1.toFixed(1));
        line.setAttribute('x2', x2.toFixed(1));
        line.setAttribute('y2', y2.toFixed(1));
        line.setAttribute('stroke', 'var(--sk-pale-border)');
        line.setAttribute('stroke-width', '2');
        line.setAttribute('stroke-linecap', 'round');
        minorTicksGroup.appendChild(line);
      }
    }

    this._refs = {
      cloud1: q('cloud-1'),
      cloud2: q('cloud-2'),
      cloud3: q('cloud-3'),
      cloud4: q('cloud-4'),
      waveFar: q('wave-far'),
      waveMid: q('wave-mid'),
      waveFront: q('wave-front'),
      whitecapsMid: q('whitecaps-mid'),
      whitecapsFront: q('whitecaps-front'),
      spray1: q('foam-spray-1'),
      spray2: q('foam-spray-2'),
      ribbonsCoast: [
        { el: q('ribbon-c1'), speed: 124, period: 520, phase: 40 },
        { el: q('ribbon-c2'), speed: 148, period: 630, phase: 190 },
        { el: q('ribbon-c3'), speed: 108, period: 460, phase: 310 },
        { el: q('ribbon-c4'), speed: 136, period: 480, phase: 95 },
      ],
      ribbonsSock: [
        { el: q('ribbon-s1'), speed: 162, period: 370, phase: 15 },
        { el: q('ribbon-s2'), speed: 196, period: 440, phase: 185 },
        { el: q('ribbon-s3'), speed: 182, period: 410, phase: 70 },
        { el: q('ribbon-s4'), speed: 150, period: 365, phase: 240 },
      ],
      palms: [
        { trunk: q('palm-1-trunk'), crown: q('palm-1-crown'), bx: 110, by: 832, cx: 148, cy: -74, x: 180, kT: 4.5, kC: 8.5, w: 2.3 },
        { trunk: q('palm-2-trunk'), crown: q('palm-2-crown'), bx: 284, by: 836, cx: 114, cy: -54, x: 340, kT: 3.8, kC: 7.5, w: 2.7 },
        { trunk: q('palm-3-trunk'), crown: q('palm-3-crown'), bx: 600, by: 824, cx: 128, cy: -65, x: 660, kT: 4.2, kC: 8.0, w: 2.5 },
        { trunk: q('palm-4-trunk'), crown: q('palm-4-crown'), bx: 700, by: 828, cx: 104, cy: -50, x: 750, kT: 3.6, kC: 7.2, w: 2.9 },
        { trunk: q('palm-5-trunk'), crown: q('palm-5-crown'), bx: 1622, by: 818, cx: 120, cy: -172, x: 1680, kT: 5.2, kC: 9.5, w: 2.1 },
        { trunk: q('palm-6-trunk'), crown: q('palm-6-crown'), bx: 1740, by: 824, cx: 97, cy: -123, x: 1790, kT: 4.4, kC: 8.4, w: 2.6 },
      ],
      grasses: [
        { el: q('grass-1'), x: 56, y: 814, k: 11, w: 4.6, delay: 0.06 },
        { el: q('grass-2'), x: 658, y: 808, k: 10, w: 4.2, delay: 0.72 },
        { el: q('grass-3'), x: 1668, y: 804, k: 12, w: 4.9, delay: 1.85 },
      ],
      clockSweep: q('clock-sweep'),
      sweepSector: q('sweep-sector'),
      sweepEdge: q('sweep-edge'),
      sweepArc: q('sweep-arc'),
      clockHand: q('clock-hand'),
      sockBands: [
        q('sock-b0'),
        q('sock-b1'),
        q('sock-b2'),
        q('sock-b3'),
        q('sock-b4'),
      ],
      sockDetails: [
        q('sock-s0'),
        q('sock-s1'),
        q('sock-s2'),
        q('sock-s3'),
        q('sock-s4'),
      ],
      sockHem: q('sock-hem'),
    };
  },

  step(n, api) {
    const clamped = Math.max(1, Math.min(3, Math.round(n || 1)));
    this._prevStep = this._step;
    this._step = clamped;
    if (this._refs && this._step < 3) {
      this._refs.clockSweep.setAttribute('opacity', '0');
      this._refs.clockHand.setAttribute('transform', 'rotate(0 1176 376)');
    }
  },

  _smoothstep(a, b, x) {
    const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
    return t * t * (3 - 2 * t);
  },

  _gustAt(t, xPos) {
    const tl = t - xPos / 900;
    const raw =
      0.48 +
      0.32 * Math.sin(0.92 * tl) +
      0.16 * Math.sin(2.18 * tl + 1.05) +
      0.04 * Math.sin(3.7 * tl - 0.6);
    const c = Math.max(0, Math.min(1, raw));
    return Math.pow(c, 1.55);
  },

  _updateWindsock(refs, t, gustMix) {
    const x0 = 1474;
    const y0 = 404;
    const r0 = 66;
    const r1 = 29;
    const localGust = this._gustAt(t, 1480);
    const g = gustMix * localGust;
    const baseLen = 308 + 24 * g + 4 * gustMix;
    const droopMax = 78 - 72 * g;
    const tailLift = -14 * g;

    const segs = 5;
    const sub = 4;
    const total = segs * sub;
    const pts = [];

    for (let i = 0; i <= total; i++) {
      const s = i / total;
      const x = x0 + baseLen * s;
      const droop = droopMax * Math.pow(s, 1.32) + tailLift * Math.pow(s, 1.8);
      const calmWave = (2.2 + 9.5 * Math.pow(s, 1.25)) * Math.sin(7.2 * s - 5.4 * t);
      const gustWave =
        g *
        (17.5 * Math.pow(s, 1.15) * Math.sin(9.6 * s - 13.8 * t) +
          5.2 * s * Math.sin(15.4 * s - 19.6 * t + 0.8));
      const billow =
        1 +
        0.04 * Math.sin(5.2 * s - 8.2 * t) * (0.4 + 0.8 * g) +
        0.03 * g * Math.sin(s * Math.PI);
      const rad = (r0 + (r1 - r0) * s) * billow;
      const cy = y0 + droop + calmWave + gustWave;
      pts.push({
        x,
        top: cy - rad,
        bot: cy + rad,
        rad,
        cy,
        s,
      });
    }

    const f = (v) => v.toFixed(1);

    for (let b = 0; b < segs; b++) {
      const start = b * sub;
      const end = start + sub;
      let d = '';

      if (b === 0) {
        d = `M ${f(pts[0].x)} ${f(pts[0].top)}`;
        for (let k = 1; k <= end; k++) {
          d += ` L ${f(pts[k].x)} ${f(pts[k].top)}`;
        }
        d += ` L ${f(pts[end].x)} ${f(pts[end].bot)}`;
        for (let k = end - 1; k >= 0; k--) {
          d += ` L ${f(pts[k].x)} ${f(pts[k].bot)}`;
        }
        d += ` A 18 66 0 0 0 ${f(pts[0].x)} ${f(pts[0].top)} Z`;
      } else {
        d = `M ${f(pts[start].x)} ${f(pts[start].top)}`;
        for (let k = start + 1; k <= end; k++) {
          d += ` L ${f(pts[k].x)} ${f(pts[k].top)}`;
        }
        for (let k = end; k >= start; k--) {
          d += ` L ${f(pts[k].x)} ${f(pts[k].bot)}`;
        }
        d += ' Z';
      }

      refs.sockBands[b].setAttribute('d', d);

      if (b % 2 === 0) {
        const pA = pts[start + 0];
        const pB = pts[start + 1];
        const pC = pts[end - 1];
        const pD = pts[end];
        const dH = `M ${f(pA.x + 5)} ${f(pA.top + 9)} L ${f(pB.x)} ${f(pB.top + 8)} L ${f(pC.x)} ${f(pC.top + 8)} L ${f(pD.x - 5)} ${f(pD.top + 8)}`;
        refs.sockDetails[b].setAttribute('d', dH);
      } else {
        let dS = `M ${f(pts[start].x + 2)} ${f(pts[start].cy + pts[start].rad * 0.44)}`;
        for (let k = start + 1; k <= end; k++) {
          const px = k === end ? pts[k].x - 2 : pts[k].x;
          dS += ` L ${f(px)} ${f(pts[k].cy + pts[k].rad * 0.44)}`;
        }
        for (let k = end; k >= start; k--) {
          const px = k === end ? pts[k].x - 2 : k === start ? pts[k].x + 2 : pts[k].x;
          dS += ` L ${f(px)} ${f(pts[k].bot - 2)}`;
        }
        dS += ' Z';
        refs.sockDetails[b].setAttribute('d', dS);
      }
    }

    const pTail = pts[total];
    const pPre = pts[total - 1];
    const hx = pTail.x - 8;
    const preRatio = (hx - pPre.x) / Math.max(1, pTail.x - pPre.x);
    const hTop = pPre.top + (pTail.top - pPre.top) * preRatio;
    const hBot = pPre.bot + (pTail.bot - pPre.bot) * preRatio;
    const dHem = `M ${f(hx)} ${f(hTop)} L ${f(pTail.x)} ${f(pTail.top)} L ${f(pTail.x)} ${f(pTail.bot)} L ${f(hx)} ${f(hBot)} Z`;
    refs.sockHem.setAttribute('d', dHem);
  },

  draw(api, t) {
    const refs = this._refs;
    if (!refs) return;

    const step = this._step;
    const stepElapsed = Math.max(0, t - (api.stepStarted || 0));

    let gustMix = 0;
    if (step === 1) {
      if (this._prevStep >= 2) {
        gustMix = 1 - this._smoothstep(0, 0.9, stepElapsed);
      } else {
        gustMix = 0;
      }
    } else if (this._prevStep === 1) {
      gustMix = this._smoothstep(0, 0.85, stepElapsed);
    } else {
      gustMix = 1;
    }

    // 1. Quiet drifting clouds
    const drift = (speed, span, base) => ((t * speed + base) % span) - 90;
    refs.cloud1.setAttribute('transform', `translate(${(Math.sin(t * 0.14) * 26 + ((t * 9) % 180) - 90).toFixed(1)} 0)`);
    refs.cloud2.setAttribute('transform', `translate(${(Math.sin(t * 0.11 + 1.2) * 22 + ((t * 6.5) % 140) - 70).toFixed(1)} 0)`);
    refs.cloud3.setAttribute('transform', `translate(${(Math.sin(t * 0.16 + 2.4) * 18 + drift(5, 90, 20) * 0.2).toFixed(1)} 0)`);
    refs.cloud4.setAttribute('transform', `translate(${(Math.sin(t * 0.12 + 0.5) * 14).toFixed(1)} 0)`);

    // 2. Rolling sea & wind-driven whitecaps
    const wFarX = ((t * 14) % 120) - 60;
    const wMidX = ((t * 30 + gustMix * 8 * Math.sin(0.9 * t)) % 120) - 60;
    const wFrontX = ((t * 42 + gustMix * 11 * Math.sin(0.92 * t)) % 120) - 60;
    const wFarY = Math.sin(t * 1.1) * 1.8;
    const wMidY = Math.sin(t * 1.6 + 0.8) * (2.6 + 1.6 * gustMix);
    const wFrontY = Math.sin(t * 1.9 + 2.1) * (3.2 + 2.2 * gustMix);

    refs.waveFar.setAttribute('transform', `translate(${wFarX.toFixed(1)} ${wFarY.toFixed(1)})`);
    refs.waveMid.setAttribute('transform', `translate(${wMidX.toFixed(1)} ${wMidY.toFixed(1)})`);
    refs.waveFront.setAttribute('transform', `translate(${wFrontX.toFixed(1)} ${wFrontY.toFixed(1)})`);

    const capMidX = Math.sin(t * 1.6 + 0.8) * (10 + 8 * gustMix);
    const capFrontX = Math.sin(t * 1.9 + 2.1) * (12 + 10 * gustMix);
    refs.whitecapsMid.setAttribute('transform', `translate(${capMidX.toFixed(1)} ${wMidY.toFixed(1)})`);
    refs.whitecapsFront.setAttribute('transform', `translate(${capFrontX.toFixed(1)} ${wFrontY.toFixed(1)})`);

    const sp1 = Math.sin(t * 3.1) * (4 + 8 * gustMix);
    const sp2 = Math.sin(t * 3.4 + 1.4) * (4 + 9 * gustMix);
    refs.spray1.setAttribute('transform', `translate(${(capFrontX + sp1).toFixed(1)} ${(wFrontY - 2 * gustMix).toFixed(1)})`);
    refs.spray2.setAttribute('transform', `translate(${(capFrontX + sp2).toFixed(1)} ${(wFrontY - 2 * gustMix).toFixed(1)})`);

    // 3. Streaming wind ribbons (always forward left -> right)
    const ribbonSurge = gustMix * 28 * Math.sin(0.92 * t);
    for (let i = 0; i < refs.ribbonsCoast.length; i++) {
      const r = refs.ribbonsCoast[i];
      const off = -((r.speed * t + ribbonSurge * (0.7 + 0.1 * i) + r.phase) % r.period);
      r.el.setAttribute('stroke-dashoffset', off.toFixed(1));
    }
    const sockSurge = gustMix * 34 * Math.sin(0.92 * (t - 1.64));
    for (let i = 0; i < refs.ribbonsSock.length; i++) {
      const r = refs.ribbonsSock[i];
      const off = -((r.speed * t + sockSurge * (0.8 + 0.08 * i) + r.phase) % r.period);
      r.el.setAttribute('stroke-dashoffset', off.toFixed(1));
    }

    // 4. Palms & dune grass bending in travelling coastal gusts
    for (let i = 0; i < refs.palms.length; i++) {
      const p = refs.palms[i];
      const gLoc = gustMix * this._gustAt(t, p.x);
      const calmOsc = 0.65 * (0.5 + 0.5 * Math.sin(p.w * t + i * 1.1));
      const flutter = gLoc * 1.6 * Math.sin(p.w * 2.4 * t + i);
      const trunkRot = Math.max(0, calmOsc * 0.8 + gLoc * p.kT + flutter * 0.35);
      const crownRot = Math.max(0, calmOsc * 1.8 + gLoc * p.kC + flutter);
      p.trunk.setAttribute('transform', `translate(${p.bx} ${p.by}) rotate(${trunkRot.toFixed(2)})`);
      p.crown.setAttribute('transform', `translate(${p.cx} ${p.cy}) rotate(${crownRot.toFixed(2)})`);
    }

    for (let i = 0; i < refs.grasses.length; i++) {
      const gr = refs.grasses[i];
      const gLoc = gustMix * this._gustAt(t, gr.x);
      const sway = 2.2 * (0.5 + 0.5 * Math.sin(gr.w * t + i)) + gLoc * gr.k + gLoc * 3 * Math.sin(gr.w * 2.2 * t);
      gr.el.setAttribute('transform', `translate(${gr.x} ${gr.y}) rotate(${sway.toFixed(2)})`);
    }

    // 5. Hero windsock fabric dynamics
    this._updateWindsock(refs, t, gustMix);

    // 6. Round 1-minute averaging clock (sweep hidden in steps 1 & 2)
    if (step === 3) {
      const period = 16.0;
      const fillFrac = 0.92;
      const u = (stepElapsed % period) / period;
      const sweepRatio = Math.min(1, u / fillFrac);
      const deg = Math.min(359.8, sweepRatio * 360);

      let op = this._smoothstep(0, 0.35, stepElapsed);
      if (u > fillFrac) {
        op *= 1 - this._smoothstep(fillFrac, 1.0, u);
      }

      const cx = 1176;
      const cy = 376;
      const rSec = 70;
      const rArc = 78;
      const rad = ((deg - 90) * Math.PI) / 180;
      const large = deg > 180 ? 1 : 0;

      const sx = cx + Math.cos(rad) * rSec;
      const sy = cy + Math.sin(rad) * rSec;
      const ax = cx + Math.cos(rad) * rArc;
      const ay = cy + Math.sin(rad) * rArc;

      refs.clockSweep.setAttribute('opacity', op.toFixed(3));
      if (deg > 0.3) {
        refs.sweepSector.setAttribute(
          'd',
          `M ${cx} ${cy} L ${cx} ${cy - rSec} A ${rSec} ${rSec} 0 ${large} 1 ${sx.toFixed(1)} ${sy.toFixed(1)} Z`
        );
        refs.sweepEdge.setAttribute(
          'd',
          `M ${cx} ${cy} L ${sx.toFixed(1)} ${sy.toFixed(1)}`
        );
        refs.sweepArc.setAttribute(
          'd',
          `M ${cx} ${cy - rArc} A ${rArc} ${rArc} 0 ${large} 1 ${ax.toFixed(1)} ${ay.toFixed(1)}`
        );
      } else {
        refs.sweepSector.setAttribute('d', `M ${cx} ${cy} Z`);
        refs.sweepEdge.setAttribute('d', `M ${cx} ${cy} L ${cx} ${cy - rSec}`);
        refs.sweepArc.setAttribute('d', `M ${cx} ${cy - rArc}`);
      }

      refs.clockHand.setAttribute('transform', `rotate(${deg.toFixed(2)} ${cx} ${cy})`);
    } else {
      refs.clockSweep.setAttribute('opacity', '0');
      refs.clockHand.setAttribute('transform', 'rotate(0 1176 376)');
    }
  },

  dispose() {
    this._refs = null;
  },
});

Scene.register('parcel-middle', {
  els: null,
  currentStep: 0,
  firstActiveT: null,
  rollerCount: 39,
  rollerPitch: 50,
  rollerStartX: 10,
  rollerY: 732,
  rollerRadius: 12,
  scissorLen: 112,

  setup(api) {
    const svg = api.slide;
    const NS = 'http://www.w3.org/2000/svg';
    const mk = (tag, attrs) => {
      const el = document.createElementNS(NS, tag);
      for (const k in attrs) el.setAttribute(k, attrs[k]);
      return el;
    };

    const drumsHost = svg.querySelector('#parcel-middle-roller-drums');
    const rollersHost = svg.querySelector('#parcel-middle-rollers');
    const boltsHost = svg.querySelector('#parcel-middle-rail-bolts');
    const spokes = [];

    if (drumsHost && rollersHost) {
      drumsHost.replaceChildren();
      rollersHost.replaceChildren();
      for (let i = 0; i < this.rollerCount; i++) {
        const cx = this.rollerStartX + i * this.rollerPitch;
        drumsHost.appendChild(mk('circle', {
          cx: String(cx),
          cy: String(this.rollerY),
          r: String(this.rollerRadius),
          fill: 'var(--sk-pale)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.6',
        }));

        const wrap = mk('g', { transform: 'translate(' + cx + ' ' + this.rollerY + ')' });
        wrap.appendChild(mk('circle', {
          cx: '0',
          cy: '0',
          r: '9.5',
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.2',
        }));
        const rot = mk('g', {});
        rot.appendChild(mk('use', { href: '#parcel-middle-roller-spoke' }));
        wrap.appendChild(rot);
        rollersHost.appendChild(wrap);
        spokes.push(rot);
      }
    }

    if (boltsHost) {
      boltsHost.replaceChildren();
      for (let bx = 42; bx <= 1882; bx += 140) {
        boltsHost.appendChild(mk('use', {
          href: '#parcel-middle-bolt',
          x: String(bx),
          y: '749',
        }));
      }
    }

    this.els = {
      row: svg.querySelector('#parcel-middle-row'),
      spokes,
      motorPulley: svg.querySelector('#parcel-middle-motor-pulley'),
      drivenPulley: svg.querySelector('#parcel-middle-driven-pulley'),
      beltTicks: svg.querySelector('#parcel-middle-drive-belt-ticks'),
      stage1: svg.querySelector('#parcel-middle-jack-stage-1'),
      stage2: svg.querySelector('#parcel-middle-jack-stage-2'),
      stage3: svg.querySelector('#parcel-middle-jack-stage-3'),
      cap: svg.querySelector('#parcel-middle-jack-cap'),
      flapL: svg.querySelector('#parcel-middle-flap-l'),
      flapR: svg.querySelector('#parcel-middle-flap-r'),
      sc1: svg.querySelector('#parcel-middle-sc-1'),
      sc2: svg.querySelector('#parcel-middle-sc-2'),
      sc3: svg.querySelector('#parcel-middle-sc-3'),
      sc4: svg.querySelector('#parcel-middle-sc-4'),
      workerUpper: svg.querySelector('#parcel-middle-worker-upper'),
      workerHead: svg.querySelector('#parcel-middle-worker-head'),
      workerArm: svg.querySelector('#parcel-middle-worker-arm'),
      workerClip: svg.querySelector('#parcel-middle-worker-clipboard'),
      workerEye: svg.querySelector('#parcel-middle-worker-eye'),
      workerLid: svg.querySelector('#parcel-middle-worker-lid'),
      fanBlades: svg.querySelector('#parcel-middle-fan-blades'),
      tagSwing: svg.querySelector('#parcel-middle-tag-swing'),
      panelLamp: svg.querySelector('#parcel-middle-panel-lamp'),
    };

    this.currentStep = 0;
    this.firstActiveT = null;
    this.draw(api, 0, 0);
  },

  step(n, api) {
    this.currentStep = n;
    if (n >= 1 && this.firstActiveT === null) {
      this.firstActiveT = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    }
    if (n === 0) {
      this.firstActiveT = null;
    }
  },

  smoothStep(edge0, edge1, x) {
    const t = Math.max(0, Math.min(1, (x - edge0) / (edge1 - edge0)));
    return t * t * (3 - 2 * t);
  },

  jackExtension(t) {
    if (this.currentStep < 1) {
      return 0;
    }
    const base = this.firstActiveT === null ? 0 : this.firstActiveT;
    const elapsed = Math.max(0, t - base);
    const period = 7.6;
    const ph = (elapsed % period) / period;

    if (ph < 0.30) {
      const u = ph / 0.30;
      const eased = 1 - Math.pow(1 - u, 3);
      const settle = Math.sin(u * Math.PI) * 0.02;
      return Math.max(0, Math.min(1, eased + settle * (1 - u)));
    }
    if (ph < 0.56) {
      const holdT = (ph - 0.30) / 0.26;
      return 0.99 + 0.01 * Math.cos(holdT * Math.PI * 2);
    }
    if (ph < 0.86) {
      const u = (ph - 0.56) / 0.30;
      return 1 - this.smoothStep(0, 1, u);
    }
    return 0;
  },

  beltOffset(t) {
    if (this.currentStep < 1) {
      return 0;
    }
    const base = this.firstActiveT === null ? 0 : this.firstActiveT;
    const elapsed = Math.max(0, t - base);
    const omega = (2 * Math.PI) / 6.2;
    const norm = Math.tanh(1.85);
    return 32 * (Math.tanh(1.85 * Math.sin(omega * elapsed)) / norm);
  },

  draw(api, t, dt) {
    const e = this.els;
    if (!e) return;

    if (this.currentStep >= 1 && this.firstActiveT === null) {
      this.firstActiveT = api && typeof api.stepStarted === 'number' ? api.stepStarted : t;
    }

    const dx = this.beltOffset(t);
    const ext = this.jackExtension(t);

    if (e.row) {
      e.row.setAttribute('transform', 'translate(' + dx.toFixed(2) + ' 0)');
    }

    const rollerDeg = (dx / (2 * Math.PI * this.rollerRadius)) * 360;
    const rollerRot = 'rotate(' + rollerDeg.toFixed(2) + ')';
    for (let i = 0; i < e.spokes.length; i++) {
      e.spokes[i].setAttribute('transform', rollerRot);
    }

    if (e.drivenPulley) {
      e.drivenPulley.setAttribute('transform', 'rotate(' + (rollerDeg * 0.86).toFixed(2) + ')');
    }
    if (e.motorPulley) {
      e.motorPulley.setAttribute('transform', 'rotate(' + (rollerDeg * 1.15).toFixed(2) + ')');
    }
    if (e.beltTicks) {
      e.beltTicks.setAttribute('stroke-dashoffset', (-dx * 0.92).toFixed(2));
    }

    const lift = 192 * ext;
    const y1 = -208 - 64 * ext;
    const y2 = -208 - 128 * ext;
    const y3 = -208 - lift;

    if (e.stage1) e.stage1.setAttribute('transform', 'translate(0 ' + y1.toFixed(2) + ')');
    if (e.stage2) e.stage2.setAttribute('transform', 'translate(0 ' + y2.toFixed(2) + ')');
    if (e.stage3) e.stage3.setAttribute('transform', 'translate(0 ' + y3.toFixed(2) + ')');
    if (e.cap) e.cap.setAttribute('transform', 'translate(0 ' + y3.toFixed(2) + ')');

    const hStage = (8 + lift) * 0.5;
    const s = Math.sqrt(Math.max(1, this.scissorLen * this.scissorLen - hStage * hStage));
    const alphaDeg = (Math.atan2(hStage, s) * 180) / Math.PI;
    const yMidLo = -200 - hStage * 0.5;
    const yMidHi = -200 - hStage * 1.5;

    if (e.sc1) e.sc1.setAttribute('transform', 'translate(0 ' + yMidLo.toFixed(2) + ') rotate(' + alphaDeg.toFixed(2) + ')');
    if (e.sc2) e.sc2.setAttribute('transform', 'translate(0 ' + yMidLo.toFixed(2) + ') rotate(' + (-alphaDeg).toFixed(2) + ')');
    if (e.sc3) e.sc3.setAttribute('transform', 'translate(0 ' + yMidHi.toFixed(2) + ') rotate(' + alphaDeg.toFixed(2) + ')');
    if (e.sc4) e.sc4.setAttribute('transform', 'translate(0 ' + yMidHi.toFixed(2) + ') rotate(' + (-alphaDeg).toFixed(2) + ')');

    const flapAngle = 32 + 26 * ext;
    if (e.flapL) e.flapL.setAttribute('transform', 'rotate(' + (-flapAngle).toFixed(2) + ')');
    if (e.flapR) e.flapR.setAttribute('transform', 'rotate(' + flapAngle.toFixed(2) + ')');

    const breatheY = Math.sin((2 * Math.PI * t) / 3.9) * 1.6;
    if (e.workerUpper) {
      e.workerUpper.setAttribute('transform', 'translate(1712 ' + (700 + breatheY).toFixed(2) + ')');
    }

    const capWorldX = 1412 + dx;
    const capWorldY = 720 + y3 - 27;
    const vx = 1702 - capWorldX;
    const vy = 574 - capWorldY;
    const sightDeg = (Math.atan2(vy, vx) * 180) / Math.PI;
    const headDeg = Math.max(-2, Math.min(24, (sightDeg - 14) * 0.68));
    if (e.workerHead) {
      e.workerHead.setAttribute('transform', 'translate(-4 -94) rotate(' + headDeg.toFixed(2) + ')');
    }

    const armDeg = 12 * ext + Math.sin((2 * Math.PI * t) / 4.4) * 1.2;
    if (e.workerArm) {
      e.workerArm.setAttribute('transform', 'translate(-8 -76) rotate(' + armDeg.toFixed(2) + ')');
    }

    const clipDeg = Math.sin((2 * Math.PI * t) / 5.1) * 1.6;
    if (e.workerClip) {
      e.workerClip.setAttribute('transform', 'translate(-8 -62) rotate(' + clipDeg.toFixed(2) + ')');
    }

    const blinkPhase = (t + 1.4) % 4.7;
    const isBlink = blinkPhase > 4.54;
    if (e.workerEye) e.workerEye.setAttribute('opacity', isBlink ? '0' : '1');
    if (e.workerLid) e.workerLid.setAttribute('opacity', isBlink ? '1' : '0');

    if (e.fanBlades) {
      e.fanBlades.setAttribute('transform', 'rotate(' + ((t * 145) % 360).toFixed(1) + ')');
    }

    if (e.tagSwing) {
      const sway = Math.sin((2 * Math.PI * t) / 2.85) * 6.5 + Math.sin((2 * Math.PI * t) / 6.2) * 1.8;
      e.tagSwing.setAttribute('transform', 'rotate(' + sway.toFixed(2) + ')');
    }

    if (e.panelLamp) {
      const lampOp = 0.72 + 0.28 * Math.sin((2 * Math.PI * t) / 2.1);
      e.panelLamp.setAttribute('opacity', lampOp.toFixed(2));
    }
  },

  dispose() {
    this.els = null;
    this.currentStep = 0;
    this.firstActiveT = null;
  },
});

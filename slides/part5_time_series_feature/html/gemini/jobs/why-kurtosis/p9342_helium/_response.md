JavaScript
FILE: scene.js
Scene.register('why-kurtosis', {
  els: null,
  ribs: null,
  lugs: null,
  natWaves: null,
  rfiWaves: null,
  ripples: null,
  currentStep: 1,
  depFrom: 0,
  depNow: 0,
  extraFrom: 0,
  extraNow: 0,
  initialized: false,

  _ns: 'http://www.w3.org/2000/svg',

  _mk(tag, attrs) {
    const el = document.createElementNS(this._ns, tag);
    if (attrs) {
      for (const k in attrs) {
        if (Object.prototype.hasOwnProperty.call(attrs, k)) {
          el.setAttribute(k, String(attrs[k]));
        }
      }
    }
    return el;
  },

  _clear(node) {
    if (!node) return;
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  },

  _clamp01(v) {
    return v < 0 ? 0 : (v > 1 ? 1 : v);
  },

  _smooth(u) {
    const c = this._clamp01(u);
    return c * c * (3 - 2 * c);
  },

  _waveEnv(u) {
    if (u < 0.14) return this._smooth(u / 0.14);
    if (u > 0.84) return this._smooth((1 - u) / 0.16);
    return 1;
  },

  setup(api) {
    const root = api.slide;
    const q = (sel) => root.querySelector(sel);

    this.els = {
      orbit: q('#why-kurtosis-orbit-track'),
      sat: q('#why-kurtosis-sat-assembly'),
      leader: q('#why-kurtosis-leader-line'),
      hubMark: q('#why-kurtosis-hub-mark'),
      dishHit: q('#why-kurtosis-dish-hit'),
      pulse0: q('#why-kurtosis-tx-pulse-0'),
      pulse1: q('#why-kurtosis-tx-pulse-1'),
      departures: q('#why-kurtosis-departures'),
      arrL: q('#why-kurtosis-arrow-left'),
      arrR: q('#why-kurtosis-arrow-right'),
      chevL: q('#why-kurtosis-chev-left'),
      chevR: q('#why-kurtosis-chev-right'),
      cloud0: q('#why-kurtosis-cloud-0'),
      cloud1: q('#why-kurtosis-cloud-1'),
    };

    const gridGroup = q('#why-kurtosis-solar-grids');
    this._clear(gridGroup);
    if (gridGroup) {
      const panelXs = [-298, -227, -156, 92, 163, 234];
      for (let i = 0; i < panelXs.length; i++) {
        const px = panelXs[i];
        for (let c = 1; c <= 2; c++) {
          const lx = px + c * 21.33;
          gridGroup.appendChild(this._mk('line', {
            x1: lx.toFixed(1), y1: '-30', x2: lx.toFixed(1), y2: '30',
            stroke: 'var(--sk-pale-border)', 'stroke-width': '1.8', opacity: '0.8'
          }));
        }
        for (let r = 1; r <= 3; r++) {
          const ly = -32 + r * 16;
          gridGroup.appendChild(this._mk('line', {
            x1: px + 2, y1: ly, x2: px + 62, y2: ly,
            stroke: 'var(--sk-pale-border)', 'stroke-width': '1.8', opacity: '0.8'
          }));
        }
      }
    }

    const ribsGroup = q('#why-kurtosis-dish-ribs');
    this._clear(ribsGroup);
    this.ribs = [];
    if (ribsGroup) {
      for (let i = 0; i < 10; i++) {
        const ln = this._mk('line', {
          x1: '0', y1: '0', x2: '0', y2: '0',
          stroke: 'var(--sk-blue-line)', 'stroke-width': '2.3',
          'stroke-linecap': 'round'
        });
        ribsGroup.appendChild(ln);
        this.ribs.push(ln);
      }
    }

    const lugsGroup = q('#why-kurtosis-dish-lugs');
    this._clear(lugsGroup);
    this.lugs = [];
    if (lugsGroup) {
      for (let i = 0; i < 8; i++) {
        const dot = this._mk('circle', {
          cx: '0', cy: '0', r: '3.6',
          fill: 'var(--sk-card)', stroke: 'var(--sk-navy)', 'stroke-width': '2.2'
        });
        lugsGroup.appendChild(dot);
        this.lugs.push(dot);
      }
    }

    const ripplesGroup = q('#why-kurtosis-ripples');
    this._clear(ripplesGroup);
    this.ripples = [];
    const rippleSpecs = [
      { x: 840, y: 786, w: 34, ph: 0.0, spd: 9 },
      { x: 960, y: 814, w: 46, ph: 1.7, spd: 12 },
      { x: 882, y: 846, w: 38, ph: 3.1, spd: 10 },
      { x: 1624, y: 790, w: 38, ph: 0.9, spd: 11 },
      { x: 1756, y: 818, w: 30, ph: 2.3, spd: 8 },
      { x: 1848, y: 844, w: 36, ph: 4.0, spd: 10 },
    ];
    if (ripplesGroup) {
      for (let i = 0; i < rippleSpecs.length; i++) {
        const sp = rippleSpecs[i];
        const ln = this._mk('line', {
          x1: -sp.w * 0.5, y1: '0', x2: sp.w * 0.5, y2: '0',
          stroke: 'var(--sk-pale-strong)', 'stroke-width': '3',
          'stroke-linecap': 'round', opacity: '0.68'
        });
        ripplesGroup.appendChild(ln);
        this.ripples.push({ el: ln, x: sp.x, y: sp.y, ph: sp.ph, spd: sp.spd });
      }
    }

    const wavesGroup = q('#why-kurtosis-waves');
    this._clear(wavesGroup);
    this.natWaves = [];
    this.rfiWaves = [];
    if (wavesGroup) {
      for (let i = 0; i < 6; i++) {
        const g = this._mk('g', { opacity: '0' });
        g.appendChild(this._mk('path', {
          d: 'M -58 9 Q 0 -16 58 9',
          fill: 'none', stroke: 'var(--sk-blue-line)', 'stroke-width': '3.5',
          'stroke-linecap': 'round'
        }));
        wavesGroup.appendChild(g);
        this.natWaves.push(g);
      }

      for (let i = 0; i < 4; i++) {
        const g = this._mk('g', { opacity: '0' });
        g.appendChild(this._mk('path', {
          d: 'M -34 10 Q 0 -11 34 10',
          fill: 'none', stroke: 'var(--sk-accent)', 'stroke-width': '4.4',
          'stroke-linecap': 'round'
        }));
        g.appendChild(this._mk('path', {
          d: 'M -24 21 Q 0 5 24 21',
          fill: 'none', stroke: 'var(--sk-accent)', 'stroke-width': '2.4',
          'stroke-linecap': 'round', 'stroke-opacity': '0.58'
        }));
        wavesGroup.appendChild(g);
        this.rfiWaves.push(g);
      }
    }

    this.currentStep = 1;
    this.depFrom = 0;
    this.depNow = 0;
    this.extraFrom = 0;
    this.extraNow = 0;
    this.initialized = true;
  },

  step(n, api) {
    const next = n < 1 ? 1 : (n > 3 ? 3 : (n | 0));
    if (next !== this.currentStep) {
      this.depFrom = this.depNow;
      this.extraFrom = this.extraNow;
      this.currentStep = next;
    }
    if (api && typeof api.stepStarted === 'undefined') {
      this.depFrom = this.currentStep >= 2 ? 1 : 0;
      this.extraFrom = this.currentStep >= 3 ? 1 : 0;
    }
  },

  draw(api, t) {
    if (!this.initialized || !this.els) return;
    const e = this.els;
    const started = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
    const trans = this._smooth((t - started) / 0.58);

    const depTarget = this.currentStep >= 2 ? 1 : 0;
    const extraTarget = this.currentStep >= 3 ? 1 : 0;
    const dep = this.depFrom + (depTarget - this.depFrom) * trans;
    const extra = this.extraFrom + (extraTarget - this.extraFrom) * trans;
    this.depNow = dep;
    this.extraNow = extra;

    // Orbital dashed track drift
    if (e.orbit) {
      const dashOff = (t * 14) % 28;
      e.orbit.setAttribute('stroke-dashoffset', dashOff.toFixed(2));
    }

    // Gentle satellite assembly orbital float
    const bobY = Math.sin(t * 0.68) * 2.5;
    if (e.sat) {
      e.sat.setAttribute('transform', 'translate(0 ' + bobY.toFixed(2) + ')');
    }
    if (e.leader) {
      e.leader.setAttribute('y1', (386 + bobY).toFixed(2));
    }

    // Steady reflector rotation
    const spinPhase = t * 1.42;
    if (e.hubMark) {
      const mx = Math.sin(spinPhase) * 11 - 4;
      e.hubMark.setAttribute('x', mx.toFixed(2));
    }
    for (let i = 0; i < this.ribs.length; i++) {
      const a = spinPhase + (i * Math.PI * 2) / this.ribs.length;
      const rx = Math.cos(a) * 108;
      const ry = Math.sin(a) * 37;
      this.ribs[i].setAttribute('x2', rx.toFixed(1));
      this.ribs[i].setAttribute('y2', ry.toFixed(1));
    }
    for (let i = 0; i < this.lugs.length; i++) {
      const a = spinPhase + (i * Math.PI * 2) / this.lugs.length;
      const lx = Math.cos(a) * 112;
      const ly = Math.sin(a) * 40;
      this.lugs[i].setAttribute('cx', lx.toFixed(1));
      this.lugs[i].setAttribute('cy', ly.toFixed(1));
    }

    // Natural emission wave fronts: soil (1355, 740) -> reflector underside (1312, 530)
    const natRate = 0.23;
    for (let i = 0; i < this.natWaves.length; i++) {
      const raw = t * natRate + i / 6;
      const u = raw - Math.floor(raw);
      const vis = (i % 2 === 0) ? 1 : extra;
      const op = vis * this._waveEnv(u) * 0.92;
      const x = 1355 + (1312 - 1355) * u;
      const y = 740 + (530 - 740) * u;
      const sc = 0.88 + 0.14 * Math.sin(u * Math.PI * 0.85);
      const g = this.natWaves[i];
      g.setAttribute('opacity', op.toFixed(3));
      g.setAttribute('transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ') rotate(-11.6) scale(' + sc.toFixed(3) + ')');
    }

    // Orange interference wave fronts: emitter tip (1201.5, 662.1) -> dish hit (1288, 524)
    const rfiRate = 0.31;
    let hitPulse = 0;
    for (let i = 0; i < this.rfiWaves.length; i++) {
      const raw = t * rfiRate + i / 4;
      const u = raw - Math.floor(raw);
      const vis = (i % 2 === 0) ? 1 : extra;
      const op = vis * this._waveEnv(u);
      const x = 1201.5 + (1288 - 1201.5) * u;
      const y = 662.1 + (524 - 662.1) * u;
      const sc = 0.62 + 0.56 * u;
      const g = this.rfiWaves[i];
      g.setAttribute('opacity', op.toFixed(3));
      g.setAttribute('transform', 'translate(' + x.toFixed(1) + ' ' + y.toFixed(1) + ') rotate(32.1) scale(' + sc.toFixed(3) + ')');

      if (u > 0.82 && vis > 0.05) {
        const hp = Math.sin(((u - 0.82) / 0.18) * Math.PI) * vis;
        if (hp > hitPulse) hitPulse = hp;
      }
    }

    // Reflector hit response to incoming orange interference front
    if (e.dishHit) {
      e.dishHit.setAttribute('opacity', (hitPulse * 0.85).toFixed(3));
      e.dishHit.setAttribute('rx', (18 + hitPulse * 18).toFixed(1));
      e.dishHit.setAttribute('ry', (7 + hitPulse * 7).toFixed(1));
    }

    // Transmitter tip concentric pulses
    if (e.pulse0) {
      const p0 = (t * 0.92) % 1;
      e.pulse0.setAttribute('r', (6 + p0 * 18).toFixed(1));
      e.pulse0.setAttribute('opacity', ((1 - p0) * 0.72).toFixed(3));
    }
    if (e.pulse1) {
      const p1 = (t * 0.92 + 0.5) % 1;
      e.pulse1.setAttribute('r', (6 + p1 * 18).toFixed(1));
      e.pulse1.setAttribute('opacity', ((1 - p1) * 0.72).toFixed(3));
    }

    // Gaussian instrument plate departures ("Below 3" / "Above 3")
    if (e.departures) {
      e.departures.setAttribute('opacity', dep.toFixed(3));
    }
    const barScale = 0.25 + 0.75 * dep;
    if (e.arrL) {
      e.arrL.setAttribute('transform', 'translate(1612 542) scale(' + barScale.toFixed(3) + ' 1) translate(-1612 -542)');
    }
    if (e.arrR) {
      e.arrR.setAttribute('transform', 'translate(1648 542) scale(' + barScale.toFixed(3) + ' 1) translate(-1648 -542)');
    }
    const cp = (t * 0.56) % 1;
    const cop = dep * Math.sin(cp * Math.PI) * 0.92;
    const shift = cp * 66;
    if (e.chevL) {
      e.chevL.setAttribute('opacity', cop.toFixed(3));
      e.chevL.setAttribute('transform', 'translate(' + (-shift + 18).toFixed(1) + ' 0)');
    }
    if (e.chevR) {
      e.chevR.setAttribute('opacity', cop.toFixed(3));
      e.chevR.setAttribute('transform', 'translate(' + (shift - 18).toFixed(1) + ' 0)');
    }

    // Calm Earth ripples and distant horizon clouds
    for (let i = 0; i < this.ripples.length; i++) {
      const rp = this.ripples[i];
      const dx = Math.sin(t * 0.42 + rp.ph) * rp.spd;
      rp.el.setAttribute('transform', 'translate(' + (rp.x + dx).toFixed(1) + ' ' + rp.y + ')');
    }
    if (e.cloud0) {
      const c0x = 1664 + Math.sin(t * 0.22) * 14;
      e.cloud0.setAttribute('transform', 'translate(' + c0x.toFixed(1) + ' 716)');
    }
    if (e.cloud1) {
      const c1x = 1802 + Math.sin(t * 0.18 + 2.1) * 11;
      e.cloud1.setAttribute('transform', 'translate(' + c1x.toFixed(1) + ' 742)');
    }
  },

  dispose() {
    this.els = null;
    this.ribs = null;
    this.lugs = null;
    this.natWaves = null;
    this.rfiWaves = null;
    this.ripples = null;
    this.initialized = false;
  },
});

JSON
FILE: layout.json
{
  "p1": {"x": 108, "y": 256, "w": 960},
  "p2": {"x": 108, "y": 394, "w": 960},
  "p3": {"x": 108, "y": 586, "w": 960}
}

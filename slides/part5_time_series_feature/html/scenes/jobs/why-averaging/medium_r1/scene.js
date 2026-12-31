Scene.register('why-averaging', {
  setup(api) {
    const root = api.slide;
    const q = (id) => root.querySelector('#why-averaging-' + id);

    // Three torn clouds with exact horizontal shadow spans matching their SVG paths
    this.PERIOD = 2500;
    this.SPEED = 84; // steady illustrated wind speed (px/s)
    this.PHASE0 = 640; // opens with lit gap across middle sensors and clouds on either side

    this.clouds = [
      {
        el: q('cloud-1'),
        shadow: q('shadow-1'),
        baseOffset: 0,
        spans: [
          [-42, -10],
          [6, 382],
        ],
        trailingEdge: 382,
      },
      {
        el: q('cloud-2'),
        shadow: q('shadow-2'),
        baseOffset: 730,
        spans: [
          [6, 330],
          [352, 384],
        ],
        trailingEdge: 384,
      },
      {
        el: q('cloud-3'),
        shadow: q('shadow-3'),
        baseOffset: 1450,
        spans: [
          [-50, -16],
          [8, 426],
        ],
        trailingEdge: 426,
      },
    ];

    // Six solar point sensors at their field x-coordinates
    this.sensors = [
      { id: 1, x: 240 },
      { id: 2, x: 505 },
      { id: 3, x: 655 },
      { id: 4, x: 835 },
      { id: 5, x: 1030 },
      { id: 6, x: 1215 },
    ].map((s) => ({
      x: s.x,
      dome: q('sensor-' + s.id + '-dome'),
      rays: q('sensor-' + s.id + '-rays'),
      led: q('sensor-' + s.id + '-led'),
      litState: null,
    }));

    // Step 2 moving-boundary guides (one per cloud trailing / gap leading edge)
    this.boundaryGroup = q('boundary-guides');
    this.boundaries = [
      q('boundary-a'),
      q('boundary-b'),
      q('boundary-c'),
    ];
    this.plaqueAccent = q('plaque-accent');

    // Quiet natural motions: windmill rotor, sun rays, and swaying grass tufts
    this.windmillRotor = q('windmill-rotor');
    this.sunRays = q('sun-rays');

    const grassCoords = [
      [96, 672, 0.0, 1.0],
      [168, 748, 0.6, 1.15],
      [332, 664, 1.2, 0.9],
      [376, 742, 1.7, 1.1],
      [568, 726, 2.3, 0.95],
      [618, 832, 2.9, 1.2],
      [744, 696, 3.4, 0.9],
      [778, 824, 4.0, 1.15],
      [932, 684, 4.5, 0.85],
      [958, 764, 5.1, 1.1],
      [1136, 746, 5.6, 0.95],
      [1168, 836, 0.4, 1.2],
      [1338, 666, 1.1, 0.9],
      [1372, 758, 1.9, 1.1],
      [1498, 828, 2.7, 1.15],
      [1824, 736, 3.8, 0.95],
    ];
    this.grass = grassCoords.map((g, i) => ({
      el: q('grass-' + i),
      x: g[0],
      y: g[1],
      phase: g[2],
      amp: g[3],
    }));

    this.currentStep = 1;
    this.step2Start = 0;
  },

  step(n, api) {
    this.currentStep = n;
    if (n >= 2) {
      this.step2Start = api.stepStarted || 0;
    }
  },

  draw(api, t, dt) {
    const PERIOD = this.PERIOD;
    const shift = this.PHASE0 + t * this.SPEED;
    const cloudXs = new Array(3);

    // 1. Drift clouds and their matching ground shadows at the exact same horizontal position
    for (let i = 0; i < this.clouds.length; i++) {
      const c = this.clouds[i];
      const wrapped = (((c.baseOffset + shift) % PERIOD) + PERIOD) % PERIOD - 500;
      cloudXs[i] = wrapped;
      const tr = 'translate(' + wrapped.toFixed(1) + ' 0)';
      if (c.el) c.el.setAttribute('transform', tr);
      if (c.shadow) c.shadow.setAttribute('transform', tr);
    }

    // 2. Evaluate sunlight vs. shadow at each of the six point sensors
    const edgeSoft = 18; // smooth transition band at torn cloud edge (px)
    for (let i = 0; i < this.sensors.length; i++) {
      const s = this.sensors[i];
      let shadowDepth = 0;

      for (let j = 0; j < this.clouds.length; j++) {
        const cx = cloudXs[j];
        const spans = this.clouds[j].spans;
        for (let k = 0; k < spans.length; k++) {
          const left = cx + spans[k][0];
          const right = cx + spans[k][1];
          if (s.x >= left - edgeSoft && s.x <= right + edgeSoft) {
            const distIn = Math.min(s.x - left, right - s.x);
            const cov = Math.max(0, Math.min(1, (distIn + edgeSoft) / (2 * edgeSoft)));
            if (cov > shadowDepth) shadowDepth = cov;
          }
        }
      }

      const sunLight = 1 - shadowDepth;
      const isLit = sunLight > 0.45;

      if (s.litState !== isLit) {
        s.litState = isLit;
        if (s.dome) {
          s.dome.setAttribute('fill', isLit ? 'var(--sk-accent-soft)' : 'var(--sk-pale-strong)');
          s.dome.setAttribute('stroke', isLit ? 'var(--sk-accent)' : 'var(--sk-navy)');
        }
        if (s.led) {
          s.led.setAttribute('fill', isLit ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        }
      }

      if (s.rays) {
        const rayOpacity = sunLight > 0.3 ? Math.min(1, (sunLight - 0.3) / 0.55) : 0;
        s.rays.setAttribute('opacity', rayOpacity.toFixed(2));
        if (rayOpacity > 0.01) {
          const pulse = 1 + 0.06 * Math.sin(t * 4.2 + i * 1.1);
          s.rays.setAttribute('transform', 'translate(0 ' + (-86 * (1 - pulse)).toFixed(2) + ') scale(' + pulse.toFixed(3) + ')');
        }
      }
    }

    // 3. Step 2: smoothly reveal moving cloud-gap boundary guides & emphasize the 'About 1 s' plaque
    let step2Alpha = 0;
    if (this.currentStep >= 2) {
      const elapsed = Math.max(0, t - this.step2Start);
      const u = Math.min(1, elapsed / 0.5);
      step2Alpha = u * u * (3 - 2 * u);
    }

    if (this.boundaryGroup) {
      this.boundaryGroup.setAttribute('opacity', step2Alpha.toFixed(3));
    }
    if (this.plaqueAccent) {
      const plaquePulse = step2Alpha * (0.72 + 0.28 * Math.sin(t * 2.6));
      this.plaqueAccent.setAttribute('opacity', plaquePulse.toFixed(3));
    }

    if (step2Alpha > 0.005) {
      for (let i = 0; i < this.clouds.length; i++) {
        const guide = this.boundaries[i];
        if (!guide) continue;
        const edgeX = cloudXs[i] + this.clouds[i].trailingEdge;
        // Fade each moving boundary cleanly in/out across the sensor field [140..1360]
        let fieldVis = 0;
        if (edgeX > 140 && edgeX < 1360) {
          const fadeIn = Math.min(1, (edgeX - 140) / 90);
          const fadeOut = Math.min(1, (1360 - edgeX) / 90);
          fieldVis = Math.min(fadeIn, fadeOut);
        }
        guide.setAttribute('opacity', fieldVis.toFixed(2));
        if (fieldVis > 0.01) {
          guide.setAttribute('transform', 'translate(' + edgeX.toFixed(1) + ' 0)');
        }
      }
    }

    // 4. Quiet continuous natural motions: windmill, sun rays, swaying grass
    if (this.windmillRotor) {
      const angle = (t * 62) % 360;
      this.windmillRotor.setAttribute('transform', 'translate(443 530) rotate(' + angle.toFixed(1) + ')');
    }

    if (this.sunRays) {
      const sunAngle = (t * 6) % 360;
      this.sunRays.setAttribute('transform', 'rotate(' + sunAngle.toFixed(2) + ')');
    }

    for (let i = 0; i < this.grass.length; i++) {
      const g = this.grass[i];
      if (!g.el) continue;
      // Steady rightward breeze bias + gentle multi-harmonic sway
      const sway = (4.5 + 5.0 * Math.sin(t * 2.1 + g.phase) + 1.8 * Math.sin(t * 4.7 + g.phase * 1.7)) * g.amp;
      g.el.setAttribute('transform', 'translate(' + g.x + ' ' + g.y + ') rotate(' + sway.toFixed(2) + ')');
    }
  },

  dispose() {
    this.clouds = null;
    this.sensors = null;
    this.boundaries = null;
    this.grass = null;
  },
});

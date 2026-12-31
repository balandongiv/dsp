Scene.register('why-combine', {
  setup(api) {
    const q = (id) => api.slide.querySelector('#why-combine-' + id);

    // Build mathematically exact meshing spur gear tooth paths (module m = 15)
    // Left gear: Z=16, pitch radius 120, phase 0 (tooth centered at 0 deg)
    // Right gear: Z=20, pitch radius 150, phase +9 deg (valley centered at 180 deg)
    function buildSpurGearPath(teeth, modulePx, phaseDeg) {
      const rp = (modulePx * teeth) / 2;
      const ra = rp + 0.85 * modulePx;
      const rr = rp - 1.15 * modulePx;
      const step = (Math.PI * 2) / teeth;
      const phase = (phaseDeg * Math.PI) / 180;
      const pts = [];

      for (let i = 0; i < teeth; i++) {
        const a0 = phase + i * step;
        // Symmetric involute-like trapezoidal profile with fillet clearance
        const aRoot1 = a0 - step * 0.34;
        const aPitch1 = a0 - step * 0.24;
        const aTip1 = a0 - step * 0.14;
        const aTip2 = a0 + step * 0.14;
        const aPitch2 = a0 + step * 0.24;
        const aRoot2 = a0 + step * 0.34;

        pts.push([rr * Math.cos(aRoot1), rr * Math.sin(aRoot1)]);
        pts.push([rp * Math.cos(aPitch1), rp * Math.sin(aPitch1)]);
        pts.push([ra * Math.cos(aTip1), ra * Math.sin(aTip1)]);
        pts.push([ra * Math.cos(aTip2), ra * Math.sin(aTip2)]);
        pts.push([rp * Math.cos(aPitch2), rp * Math.sin(aPitch2)]);
        pts.push([rr * Math.cos(aRoot2), rr * Math.sin(aRoot2)]);
      }

      let d = 'M ' + pts[0][0].toFixed(1) + ' ' + pts[0][1].toFixed(1);
      for (let j = 1; j < pts.length; j++) {
        d += ' L ' + pts[j][0].toFixed(1) + ' ' + pts[j][1].toFixed(1);
      }
      return d + ' Z';
    }

    const leftTeeth = q('gear-left-teeth');
    const rightTeeth = q('gear-right-teeth');
    if (leftTeeth) leftTeeth.setAttribute('d', buildSpurGearPath(16, 15, 0));
    if (rightTeeth) rightTeeth.setAttribute('d', buildSpurGearPath(20, 15, 9));

    // Precompute polyline sampler for smooth particle & signal motion
    function makePolyline(points) {
      const segs = [];
      let total = 0;
      for (let i = 0; i < points.length - 1; i++) {
        const dx = points[i + 1][0] - points[i][0];
        const dy = points[i + 1][1] - points[i][1];
        const len = Math.hypot(dx, dy);
        segs.push({
          x0: points[i][0],
          y0: points[i][1],
          dx,
          dy,
          len,
          start: total,
          nx: len > 0 ? -dy / len : 0,
          ny: len > 0 ? dx / len : 0,
        });
        total += len;
      }
      return {
        total,
        at(u, lateral) {
          const dist = (((u % 1) + 1) % 1) * total;
          for (let i = 0; i < segs.length; i++) {
            const s = segs[i];
            if (dist <= s.start + s.len || i === segs.length - 1) {
              const f = s.len > 0 ? (dist - s.start) / s.len : 0;
              const lat = lateral || 0;
              return {
                x: s.x0 + s.dx * f + s.nx * lat,
                y: s.y0 + s.dy * f + s.ny * lat,
              };
            }
          }
          return { x: points[0][0], y: points[0][1] };
        },
      };
    }

    // Clockwise oil loop polyline: sump -> left -> up -> right -> down into spray
    const oilLoop = makePolyline([
      [1168, 784],
      [818, 784],
      [808, 774],
      [808, 324],
      [818, 314],
      [1430, 314],
      [1440, 324],
      [1440, 378],
    ]);

    // Vibration cable polyline: accelerometer -> right -> bottom -> gauge box upper gland
    const vibCable = makePolyline([
      [1672, 326],
      [1858, 326],
      [1864, 336],
      [1864, 824],
      [1854, 834],
      [542, 834],
      [532, 824],
      [532, 752],
      [522, 742],
      [484, 742],
    ]);

    // Oil sensor cable polyline: sensor ring -> down -> gauge box lower gland
    const oilCable = makePolyline([
      [772, 486],
      [752, 486],
      [746, 494],
      [746, 786],
      [738, 794],
      [484, 794],
    ]);

    const particles = [];
    const particleOffsets = [-4, 3, -2, 4, -3, 2, -4, 3, 0, -3, 4, -1];
    for (let i = 0; i < 12; i++) {
      const el = q('pt-' + i);
      if (el) {
        particles.push({
          el,
          phase: i / 12,
          lat: particleOffsets[i],
        });
      }
    }

    const drops = [];
    const dropSpecs = [
      { x0: 1434, x1: 1424, phase: 0.0 },
      { x0: 1440, x1: 1440, phase: 0.17 },
      { x0: 1446, x1: 1456, phase: 0.34 },
      { x0: 1436, x1: 1429, phase: 0.51 },
      { x0: 1444, x1: 1451, phase: 0.68 },
      { x0: 1440, x1: 1440, phase: 0.85 },
    ];
    for (let i = 0; i < dropSpecs.length; i++) {
      const el = q('drop-' + i);
      if (el) drops.push({ el, ...dropSpecs[i] });
    }

    const vibPulses = [q('vp-0'), q('vp-1'), q('vp-2')].filter(Boolean);
    const oilPulses = [q('op-0'), q('op-1'), q('op-2')].filter(Boolean);

    this._state = {
      step: 1,
      leftRotor: q('gear-left-rotor'),
      rightRotor: q('gear-right-rotor'),
      pumpImpeller: q('pump-impeller'),
      oilFlow: q('oil-flow'),
      oilWave: q('oil-wave'),
      oilSurface: q('oil-surface'),
      pitHalo: q('pit-halo'),
      accelBody: q('accel-body'),
      vibArc1: q('vib-arc-1'),
      vibArc2: q('vib-arc-2'),
      sensorLed: q('sensor-led'),
      lampVibHalo: q('lamp-vib-halo'),
      lampVibCore: q('lamp-vib-core'),
      lampOilHalo: q('lamp-oil-halo'),
      lampOilCore: q('lamp-oil-core'),
      combineBridge: q('combine-bridge'),
      particles,
      drops,
      vibPulses,
      oilPulses,
      oilLoop,
      vibCable,
      oilCable,
    };
  },

  step(n, api) {
    if (this._state) {
      this._state.step = n;
    }
  },

  draw(api, t, dt) {
    const s = this._state;
    if (!s) return;

    // 1. Main motion: counterrotating spur gears with exact 16:20 kinematic ratio
    const omegaLeft = 24; // deg/s clockwise
    const omegaRight = -omegaLeft * (16 / 20); // -19.2 deg/s counter-clockwise
    const angL = (t * omegaLeft) % 360;
    const angR = (t * omegaRight) % 360;
    if (s.leftRotor) s.leftRotor.setAttribute('transform', 'rotate(' + angL.toFixed(2) + ')');
    if (s.rightRotor) s.rightRotor.setAttribute('transform', 'rotate(' + angR.toFixed(2) + ')');

    // Tooth engagement pulse at mesh point (16 teeth * 24 / 360 = 1.0667 Hz)
    const meshFreq = (16 * omegaLeft) / 360;
    const meshBeat = 0.5 + 0.5 * Math.sin(t * Math.PI * 2 * meshFreq);
    if (s.pitHalo) {
      const pitScale = 0.92 + 0.16 * meshBeat;
      s.pitHalo.setAttribute('transform', 'scale(' + pitScale.toFixed(3) + ')');
      s.pitHalo.setAttribute('opacity', (0.45 + 0.45 * meshBeat).toFixed(2));
    }

    // 2. Consequence: clockwise oil circulation, spinning pump impeller, particles, spray, sump wave
    if (s.pumpImpeller) {
      const pumpAng = (t * 115) % 360;
      s.pumpImpeller.setAttribute('transform', 'translate(978 784) rotate(' + pumpAng.toFixed(1) + ')');
    }

    if (s.oilFlow) {
      // Negative dashoffset moves dashes forward along the clockwise path
      const dashOff = -(t * 68) % 42;
      s.oilFlow.setAttribute('stroke-dashoffset', dashOff.toFixed(1));
    }

    // Move tiny dark wear particles clockwise around the oil loop
    let particleInSensor = 0;
    const loopSpeed = 0.085; // full loop every ~11.8 seconds
    for (let i = 0; i < s.particles.length; i++) {
      const p = s.particles[i];
      const u = (p.phase + t * loopSpeed) % 1;
      const pos = s.oilLoop.at(u, p.lat);
      p.el.setAttribute('cx', pos.x.toFixed(1));
      p.el.setAttribute('cy', pos.y.toFixed(1));
      // Check if particle is inside the glass sensor ring (x ~ 808, y between 466 and 506)
      if (Math.abs(pos.x - 808) < 16 && pos.y >= 466 && pos.y <= 506) {
        const proximity = 1 - Math.abs(pos.y - 486) / 20;
        if (proximity > particleInSensor) particleInSensor = proximity;
      }
    }

    if (s.sensorLed) {
      s.sensorLed.setAttribute('opacity', (0.35 + 0.65 * particleInSensor).toFixed(2));
    }

    // Return spray droplets falling from nozzle (y 408) onto meshing gears (y 538)
    for (let i = 0; i < s.drops.length; i++) {
      const d = s.drops[i];
      const u = (d.phase + t * 1.15) % 1;
      const y1 = 408 + u * 124;
      const y2 = y1 + 16;
      const x1 = d.x0 + (d.x1 - d.x0) * u;
      const x2 = d.x0 + (d.x1 - d.x0) * Math.min(1, u + 0.12);
      const op = u < 0.12 ? u / 0.12 : u > 0.85 ? (1 - u) / 0.15 : 1;
      d.el.setAttribute('x1', x1.toFixed(1));
      d.el.setAttribute('y1', y1.toFixed(1));
      d.el.setAttribute('x2', x2.toFixed(1));
      d.el.setAttribute('y2', y2.toFixed(1));
      d.el.setAttribute('opacity', op.toFixed(2));
    }

    // Gentle sump oil surface wave driven by the dipping gear teeth
    if (s.oilWave && s.oilSurface) {
      const w1 = Math.sin(t * 2.4) * 3.5;
      const w2 = Math.cos(t * 2.4 + 1.1) * 3.5;
      const wavePath =
        'M 1152 ' + (716 + w1).toFixed(1) +
        ' Q 1232 ' + (711 - w2).toFixed(1) + ' 1312 ' + (716 + w2).toFixed(1) +
        ' T 1472 ' + (716 - w1).toFixed(1) +
        ' T 1632 ' + (716 + w1).toFixed(1) +
        ' T 1790 ' + (716 - w2).toFixed(1);
      s.oilSurface.setAttribute('d', wavePath);
      s.oilWave.setAttribute('d', wavePath + ' L 1790 796 L 1152 796 Z');
    }

    // 3. Quiet secondary motion: accelerometer tremor and dual cable signal pulses
    if (s.accelBody) {
      const tremor = Math.sin(t * 28) * (0.4 + 0.65 * meshBeat);
      s.accelBody.setAttribute('transform', 'translate(0 ' + tremor.toFixed(2) + ')');
    }
    if (s.vibArc1 && s.vibArc2) {
      const arcPhase = (t * meshFreq) % 1;
      s.vibArc1.setAttribute('opacity', (0.25 + 0.75 * Math.sin(arcPhase * Math.PI)).toFixed(2));
      const arcPhase2 = (t * meshFreq + 0.35) % 1;
      s.vibArc2.setAttribute('opacity', (0.15 + 0.65 * Math.sin(arcPhase2 * Math.PI)).toFixed(2));
    }

    // Pulses traveling along vibration cable into gauge box
    const vibSpeed = 0.19;
    let vibArrive = 0;
    for (let i = 0; i < s.vibPulses.length; i++) {
      const u = (t * vibSpeed + i / s.vibPulses.length) % 1;
      const pos = s.vibCable.at(u, 0);
      const el = s.vibPulses[i];
      el.setAttribute('cx', pos.x.toFixed(1));
      el.setAttribute('cy', pos.y.toFixed(1));
      const fade = u < 0.04 ? u / 0.04 : u > 0.94 ? (1 - u) / 0.06 : 1;
      el.setAttribute('opacity', fade.toFixed(2));
      if (u > 0.86) vibArrive = Math.max(vibArrive, (u - 0.86) / 0.14);
    }

    // Pulses traveling along oil sensor cable into gauge box
    const oilCableSpeed = 0.24;
    let oilArrive = 0;
    for (let i = 0; i < s.oilPulses.length; i++) {
      const u = (t * oilCableSpeed + i / s.oilPulses.length) % 1;
      const pos = s.oilCable.at(u, 0);
      const el = s.oilPulses[i];
      el.setAttribute('cx', pos.x.toFixed(1));
      el.setAttribute('cy', pos.y.toFixed(1));
      const fade = u < 0.05 ? u / 0.05 : u > 0.93 ? (1 - u) / 0.07 : 1;
      el.setAttribute('opacity', fade.toFixed(2));
      if (u > 0.84) oilArrive = Math.max(oilArrive, (u - 0.84) / 0.16);
    }

    // Step 2 smooth reveal of combining check bridge (strictly hidden in Step 1)
    let combineMix = 0;
    if (s.step >= 2) {
      const elapsed = Math.max(0, t - (api.stepStarted || 0));
      const raw = Math.min(1, elapsed / 0.65);
      combineMix = raw * raw * (3 - 2 * raw); // smoothstep
    }

    if (s.combineBridge) {
      s.combineBridge.setAttribute('opacity', combineMix.toFixed(3));
    }

    // Dual indicator lamps on the gauge box (no values, purely connected observation lamps)
    const vibGlow = 0.35 + 0.45 * Math.max(vibArrive, 0.3 * meshBeat) + 0.2 * combineMix;
    const oilGlow = 0.35 + 0.45 * Math.max(oilArrive, 0.45 * particleInSensor) + 0.2 * combineMix;

    if (s.lampVibCore && s.lampVibHalo) {
      s.lampVibCore.setAttribute('opacity', Math.min(1, vibGlow).toFixed(2));
      s.lampVibHalo.setAttribute('opacity', (0.3 + 0.55 * Math.min(1, vibGlow)).toFixed(2));
    }
    if (s.lampOilCore && s.lampOilHalo) {
      s.lampOilCore.setAttribute('opacity', Math.min(1, oilGlow).toFixed(2));
      s.lampOilHalo.setAttribute('opacity', (0.3 + 0.55 * Math.min(1, oilGlow)).toFixed(2));
    }
  },

  dispose() {
    this._state = null;
  },
});

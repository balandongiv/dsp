Scene.register('motor-decision', {
  setup(api) {
    const SVG_NS = 'http://www.w3.org/2000/svg';
    const root = api.slide;
    const q = (id) => root.querySelector('#motor-decision-' + id);

    // Coordinate & scale constants matching the SVG geometry (rails at ±6 m/s² -> ±13.8 px => 2.3 px per m/s²)
    const X_LEFT = 346;
    const X_RIGHT = 902;
    const WINDOW_SAMPLES = 800; // 4 ball-pass periods (200 samples each) visible across the scope
    const PX_PER_SAMPLE = (X_RIGHT - X_LEFT) / WINDOW_SAMPLES;
    const SCALE_Y = 2.3;
    const HALF_CLIP = 56;
    const TICKS = [20, 0, -20];

    const el = (tag, attrs) => {
      const node = document.createElementNS(SVG_NS, tag);
      for (const k in attrs) node.setAttribute(k, String(attrs[k]));
      return node;
    };

    const valToY = (cy, v) => {
      const y = cy - v * SCALE_Y;
      if (y < cy - HALF_CLIP) return cy - HALF_CLIP;
      if (y > cy + HALF_CLIP) return cy + HALF_CLIP;
      return y;
    };

    // Keep the common scale reference on the first lane and a zero on each lane.
    const laneConfigs = [
      { id: 1, cy: 348, key: 'healthy' },
      { id: 2, cy: 482, key: 'early' },
      { id: 3, cy: 616, key: 'clipped' },
    ];

    const lanes = laneConfigs.map((cfg) => {
      const ticksG = q('ticks-' + cfg.id);
      if (ticksG) {
        ticksG.textContent = '';
        for (let i = 0; i < TICKS.length; i++) {
          const val = TICKS[i];
          if (val !== 0 && !(cfg.id === 1 && val === 20)) continue;
          const ty = valToY(cfg.cy, val);
          ticksG.appendChild(el('line', {
            x1: val === 0 ? 336 : 880,
            y1: ty.toFixed(1),
            x2: val === 0 ? 344 : 902,
            y2: ty.toFixed(1),
            stroke: 'var(--sk-navy)',
            'stroke-width': 2.8,
            'stroke-linecap': 'round',
          }));
          const txt = el('text', {
            x: val === 0 ? 324 : 867,
            y: (ty + (val === 0 ? 14 : 27)).toFixed(1),
            'text-anchor': 'end',
            'font-family': 'inherit',
            'font-size': 40,
            'font-weight': 650,
            fill: 'var(--sk-navy)',
          });
          txt.textContent = val > 0 ? '+' + val : String(val);
          ticksG.appendChild(txt);
        }
      }

      const gridG = q('grid-' + cfg.id);
      if (gridG) {
        gridG.textContent = '';
        // Horizontal reference lines at +20 and -20 m/s²
        for (let i = 0; i < TICKS.length; i++) {
          if (TICKS[i] === 0) continue;
          const gy = valToY(cfg.cy, TICKS[i]);
          gridG.appendChild(el('line', {
            x1: X_LEFT,
            y1: gy.toFixed(1),
            x2: X_RIGHT + 2,
            y2: gy.toFixed(1),
            stroke: 'var(--sk-pale-strong)',
            'stroke-width': 1.6,
          }));
        }
        // Vertical graticule lines every 200 samples (1 ball-pass interval = 139 px)
        for (let d = 1; d <= 3; d++) {
          const gx = X_LEFT + (d * (X_RIGHT - X_LEFT)) / 4;
          gridG.appendChild(el('line', {
            x1: gx.toFixed(1),
            y1: cfg.cy - HALF_CLIP,
            x2: gx.toFixed(1),
            y2: cfg.cy + HALF_CLIP,
            stroke: 'var(--sk-pale-strong)',
            'stroke-width': 1.6,
          }));
        }
      }

      return {
        id: cfg.id,
        cy: cfg.cy,
        key: cfg.key,
        group: q('lane-' + cfg.id),
        shaft: q('shaft-' + cfg.id),
        cage: q('cage-' + cfg.id),
        trace: q('trace-' + cfg.id),
        head: q('head-' + cfg.id),
        notchFlash: q('notch-flash-' + cfg.id),
        burstCue: q('burst-cue-' + cfg.id),
        rails: q('rails-' + cfg.id),
      };
    });

    // Resolve Tool 1, Tool 2, and Tool 3 animated sub-elements
    const calPage = q('cal-page');
    const oilDrop = q('oil-drop');
    const oilLever = q('oil-lever');
    const magnifier = q('magnifier');
    const magBurst = q('mag-burst');

    // Tool 3 range dial lookup (supports common dial/knob IDs and preserves base transform or bbox center)
    const dialEl =
      q('range-dial') ||
      q('dial-knob') ||
      q('dial') ||
      q('knob') ||
      q('dial-pointer') ||
      q('dial-needle') ||
      q('sensor-dial');

    let dialPivot = null;
    if (dialEl) {
      const baseT = dialEl.getAttribute('transform') || '';
      const m = baseT.match(/translate\(\s*([-\d.]+)[\s,]+([-\d.]+)\s*\)/);
      if (m) {
        dialPivot = { mode: 'translate', tx: parseFloat(m[1]), ty: parseFloat(m[2]) };
      } else {
        try {
          const box = dialEl.getBBox();
          dialPivot = { mode: 'center', cx: box.x + box.width / 2, cy: box.y + box.height / 2 };
        } catch (e) {
          dialPivot = { mode: 'center', cx: 1737, cy: 616 };
        }
      }
    }

    const sensorLed = q('clip-led') || q('sensor-led') || q('overload-led') || q('range-led');

    // Bind global Signals arrays directly (no fallback/invented data)
    const hasSignals = typeof Signals !== 'undefined' && Signals !== null;
    const dataMap = hasSignals
      ? {
          healthy: Signals.healthy || null,
          early: Signals.early || null,
          clipped: Signals.clipped || null,
        }
      : { healthy: null, early: null, clipped: null };

    // Precompute a wrapped min/max trace in sample coordinates for each lane.
    for (const lane of lanes) {
      const record = dataMap[lane.key];
      if (!record?.length || !lane.trace) continue;
      const samplesPerColumn = 4; // about 2.8 px
      const columns = [];
      for (let end = samplesPerColumn - 1; end < record.length + WINDOW_SAMPLES; end += samplesPerColumn) {
        let min = Infinity;
        let max = -Infinity;
        for (let sample = end - samplesPerColumn + 1; sample <= end; sample++) {
          const value = record[sample % record.length];
          min = Math.min(min, value);
          max = Math.max(max, value);
        }
        const x = (X_LEFT + end * PX_PER_SAMPLE).toFixed(2);
        const top = valToY(lane.cy, max).toFixed(1);
        const bottom = valToY(lane.cy, min).toFixed(1);
        columns.push((columns.length ? "L" : "M") + x + " " + top + "L" + x + " " + bottom);
      }
      lane.trace.setAttribute("d", columns.join(""));
    }

    this._s = {
      PX_PER_SAMPLE,
      WINDOW_SAMPLES,
      valToY,
      lanes,
      dataMap,
      calPage,
      oilDrop,
      oilLever,
      magnifier,
      magBurst,
      dialEl,
      dialPivot,
      sensorLed,
      step: 1,
    };

    // Apply initial step visibility immediately so data are visible on frame 0
    this.step(1, api);
  },

  step(n, api) {
    if (!this._s) return;
    this._s.step = Math.max(1, Math.min(4, n || 1));
  },

  draw(api, t, dt) {
    const s = this._s;
    if (!s) return;

    const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
    const easeOut = (u) => 1 - (1 - u) * (1 - u);
    const smoothstep = (u) => u * u * (3 - 2 * u);

    const step = s.step;
    const sinceStep = Math.max(0, t - (api.stepStarted || 0));
    const fadeIn = easeOut(clamp01(sinceStep / 0.45));

    // Lane visibility: Lane 1, 2, 3 enter with Text 1, 2, 3; all 3 run together at Step 4
    const laneOpacity = [
      1,
      step >= 2 ? (step === 2 ? fadeIn : 1) : 0,
      step >= 3 ? (step === 3 ? fadeIn : 1) : 0,
    ];

    // Bearing kinematics: shaft clockwise 1 rev / 2 s (180 deg/s), cage at 0.42 of shaft speed (75.6 deg/s)
    // 8 balls spaced 45 deg apart -> 1.68 ball passes/s, locked to 200-sample burst period (starts at sample 50)
    const shaftDeg = (t * 180) % 360;
    const cageDegTotal = t * 75.6;
    const cageDeg = cageDegTotal % 360;
    const passes = cageDegTotal / 45;
    const passPhase = passes - Math.floor(passes); // 0 when a ball is directly on the 3 o'clock notch
    const headSample = Math.floor(50 + passes * 200);

    // Impact envelope: sharp strike at notch crossing, smooth ring-down decay
    const impactEnv =
      passPhase < 0.045
        ? passPhase / 0.045
        : Math.exp(-(passPhase - 0.045) * 8.5);

    const burstCueEnv =
      passPhase < 0.06
        ? passPhase / 0.06
        : Math.exp(-(passPhase - 0.06) * 5.2);

    const shaftT = 'rotate(' + shaftDeg.toFixed(2) + ')';
    const cageT = 'rotate(' + cageDeg.toFixed(2) + ')';

    const { PX_PER_SAMPLE, WINDOW_SAMPLES, valToY, lanes, dataMap } = s;

    let clippedAtHead = false;

    for (let i = 0; i < lanes.length; i++) {
      const lane = lanes[i];
      const op = laneOpacity[i];

      if (lane.group) {
        lane.group.setAttribute('opacity', op.toFixed(3));
      }

      if (op <= 0.001) continue;

      // Rotate shaft & 8-ball cage smoothly clockwise
      if (lane.shaft) lane.shaft.setAttribute('transform', shaftT);
      if (lane.cage) lane.cage.setAttribute('transform', cageT);

      const arr = dataMap[lane.key];
      if (arr?.length && lane.trace) {
        const len = arr.length;
        const firstSample = ((headSample - WINDOW_SAMPLES) % len + len) % len;
        const offset = (firstSample * PX_PER_SAMPLE).toFixed(2);
        lane.trace.setAttribute('transform', 'translate(-' + offset + ' 0)');
        const headVal = arr[headSample % len];
        const yHead = valToY(lane.cy, headVal);
        if (lane.head) {
          lane.head.setAttribute('cy', yHead.toFixed(1));
        }

        if (lane.id === 3 && Math.abs(headVal) >= 5.95) {
          clippedAtHead = true;
        }
      }

      // Notch flash for Lanes 2 & 3 on every ball pass across the fixed notch
      if (lane.notchFlash) {
        lane.notchFlash.setAttribute('opacity', (impactEnv * 0.95).toFixed(3));
      }

      // Burst entry highlight on Lane 2 scope
      if (lane.burstCue) {
        const cueBoost = step === 2 ? 0.75 : 0.45;
        lane.burstCue.setAttribute('opacity', (burstCueEnv * cueBoost).toFixed(3));
      }

      // Clipping rail emphasis on Lane 3 whenever the waveform hits ±6 m/s²
      if (lane.rails) {
        const railOp = clippedAtHead || impactEnv > 0.35 ? 1 : 0.78;
        lane.rails.setAttribute('opacity', railOp.toFixed(3));
      }
    }

    // ---- Tool 1: Calendar corner curl & Oil can steady routine drop (independent slow rhythm) ----
    if (laneOpacity[0] > 0.001) {
      if (s.calPage) {
        const calPhase = (t % 4.6) / 4.6;
        // Gentle page corner lift and settle
        const lift = Math.sin(calPhase * Math.PI);
        const curl = 1 + 0.32 * smoothstep(clamp01(lift * 1.15 - 0.15));
        s.calPage.setAttribute(
          'transform',
          'translate(1736 392) scale(' + curl.toFixed(3) + ' ' + curl.toFixed(3) + ')'
        );
      }

      // Oil can pump + drop on a 3.4 s cycle
      const oilCycle = (t % 3.4) / 3.4;
      if (s.oilLever) {
        let leverDeg = 0;
        if (oilCycle < 0.18) {
          leverDeg = 13 * smoothstep(oilCycle / 0.18);
        } else if (oilCycle < 0.36) {
          leverDeg = 13 * (1 - smoothstep((oilCycle - 0.18) / 0.18));
        }
        s.oilLever.setAttribute('transform', 'rotate(' + leverDeg.toFixed(2) + ' 1792 346)');
      }

      if (s.oilDrop) {
        let dropY = 0;
        let dropScale = 0.2;
        let dropOp = 0;
        if (oilCycle >= 0.12 && oilCycle < 0.26) {
          const u = (oilCycle - 0.12) / 0.14;
          dropScale = 0.3 + 0.7 * smoothstep(u);
          dropOp = smoothstep(u);
        } else if (oilCycle >= 0.26 && oilCycle < 0.62) {
          const u = (oilCycle - 0.26) / 0.36;
          dropScale = 1;
          dropY = 30 * (u * u); // gravity acceleration
          dropOp = u > 0.75 ? 1 - (u - 0.75) / 0.25 : 1;
        }
        s.oilDrop.setAttribute(
          'transform',
          'translate(1747 ' + (312 + dropY).toFixed(1) + ') scale(' + dropScale.toFixed(3) + ') translate(-1747 -312)'
        );
        s.oilDrop.setAttribute('opacity', dropOp.toFixed(3));
      }
    }

    // ---- Tool 2: Magnifier tracks repeated impacts over the notch ----
    if (laneOpacity[1] > 0.001) {
      if (s.magnifier) {
        // Subtle inspection rock synced with each ball-pass burst plus a slow natural sway
        const sway = Math.sin(t * 1.1) * 1.6;
        const nudge = impactEnv * 2.4;
        const tilt = sway + impactEnv * 2.6;
        s.magnifier.setAttribute(
          'transform',
          'translate(' + (nudge * 0.4).toFixed(2) + ' ' + (-nudge * 0.8).toFixed(2) + ') rotate(' + tilt.toFixed(2) + ' 1726 468)'
        );
      }

      if (s.magBurst) {
        const waveOp = 0.18 + 0.82 * burstCueEnv;
        const waveLift = -3.5 * (1 - impactEnv) * burstCueEnv;
        s.magBurst.setAttribute('opacity', waveOp.toFixed(3));
        s.magBurst.setAttribute('transform', 'translate(0 ' + waveLift.toFixed(2) + ')');
      }
    }

    // ---- Tool 3: Sensor range dial turns smoothly to a wider range and holds (8 s cycle) ----
    if (laneOpacity[2] > 0.001) {
      const dialCycle = (t % 8.0) / 8.0;
      // 0..0.15 narrow start, 0.15..0.38 smooth turn to wider range, 0.38..0.82 hold (>= 3.5 s), 0.82..0.95 return
      let wideFrac = 0;
      if (dialCycle < 0.15) {
        wideFrac = 0;
      } else if (dialCycle < 0.38) {
        wideFrac = smoothstep((dialCycle - 0.15) / 0.23);
      } else if (dialCycle < 0.82) {
        wideFrac = 1;
      } else if (dialCycle < 0.95) {
        wideFrac = 1 - smoothstep((dialCycle - 0.82) / 0.13);
      }

      if (s.dialEl && s.dialPivot) {
        const dialAngle = wideFrac * 58; // clockwise turn toward wider range
        if (s.dialPivot.mode === 'translate') {
          s.dialEl.setAttribute(
            'transform',
            'translate(' + s.dialPivot.tx + ' ' + s.dialPivot.ty + ') rotate(' + dialAngle.toFixed(2) + ')'
          );
        } else {
          s.dialEl.setAttribute(
            'transform',
            'rotate(' + dialAngle.toFixed(2) + ' ' + s.dialPivot.cx.toFixed(1) + ' ' + s.dialPivot.cy.toFixed(1) + ')'
          );
        }
      }

      if (s.sensorLed) {
        const ledOp = clippedAtHead || impactEnv > 0.25 ? 1 : 0.3;
        s.sensorLed.setAttribute('opacity', ledOp.toFixed(3));
      }
    }
  },

  dispose() {
    this._s = null;
  },
});

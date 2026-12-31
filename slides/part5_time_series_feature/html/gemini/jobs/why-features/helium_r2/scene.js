Scene.register('why-features', (function () {
  'use strict';

  var NS = 'http://www.w3.org/2000/svg';

  // Physical constants matching scene.svg.js geometry
  var X_PEN = 1712;
  var X_WAVE_START = 44;
  var Y_CENTER = 726;
  var Y_AMP = 42;
  var V_STRIP = 70; // px/s leftward
  var GRID_PITCH = 56;
  var BRACKET_LEFT = 1414;
  var BRACKET_RIGHT = 1680;
  var EXIT_END = 1210;
  var SAMPLE_PITCH = 34;
  var BAR_MAX_W = 388;
  var RETRACE_LEFT = 380;
  var RETRACE_RIGHT = 1120;
  var RETRACE_PERIOD = 4.4;

  // Step state (pure derivation for pause, jump, and rewind)
  var currentStep = 1;
  var prevStep = 1;

  // Cached element references
  var el = {};
  var bracketDots = [];
  var exitDots = [];
  var funnelBeads = [];

  function makeEl(tag, attrs) {
    var node = document.createElementNS(NS, tag);
    if (attrs) {
      var keys = Object.keys(attrs);
      for (var i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], attrs[keys[i]]);
      }
    }
    return node;
  }

  function clearNode(node) {
    while (node && node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function smoothstep(u) {
    var c = clamp(u, 0, 1);
    return c * c * (3 - 2 * c);
  }

  // Deterministic composite waveform driven by turbine + factory drive frequencies
  function sampleSignal(ts) {
    var w1 = 0.40 * Math.sin(2 * Math.PI * 0.62 * ts);
    var w2 = 0.22 * Math.sin(2 * Math.PI * 0.23 * ts - 0.7);
    var phase1 = ((ts * 0.295) % 1 + 1) % 1;
    var bump = 0.48 * Math.exp(-Math.pow((phase1 - 0.30) / 0.085, 2));
    var phase2 = ((ts * 0.1475) % 1 + 1) % 1;
    var tap = -0.34 * Math.exp(-Math.pow((phase2 - 0.72) / 0.070, 2));
    return clamp(w1 + w2 + bump + tap, -0.95, 0.95);
  }

  function waveY(x, t) {
    var ts = t - (X_PEN - x) / V_STRIP;
    return Y_CENTER - sampleSignal(ts) * Y_AMP;
  }

  function buildGearPath(numTeeth, rRoot, rOuter) {
    var pts = [];
    var step = (Math.PI * 2) / numTeeth;
    for (var i = 0; i < numTeeth; i++) {
      var a0 = i * step;
      var a1 = a0 + step * 0.18;
      var a2 = a0 + step * 0.30;
      var a3 = a0 + step * 0.56;
      var a4 = a0 + step * 0.68;
      pts.push(
        (i === 0 ? 'M ' : 'L ') + (Math.cos(a0) * rRoot).toFixed(2) + ' ' + (Math.sin(a0) * rRoot).toFixed(2),
        'L ' + (Math.cos(a1) * rRoot).toFixed(2) + ' ' + (Math.sin(a1) * rRoot).toFixed(2),
        'L ' + (Math.cos(a2) * rOuter).toFixed(2) + ' ' + (Math.sin(a2) * rOuter).toFixed(2),
        'L ' + (Math.cos(a3) * rOuter).toFixed(2) + ' ' + (Math.sin(a3) * rOuter).toFixed(2),
        'L ' + (Math.cos(a4) * rRoot).toFixed(2) + ' ' + (Math.sin(a4) * rRoot).toFixed(2)
      );
    }
    pts.push('Z');
    return pts.join(' ');
  }

  function buildStaticDetails() {
    var i, a, g;

    // 1. Scrolling vertical chart gridlines (covers x 0..1960 with margin for wrap)
    clearNode(el.grid);
    for (var gx = 0; gx <= 1960; gx += GRID_PITCH) {
      el.grid.appendChild(makeEl('line', {
        x1: gx,
        y1: 622,
        x2: gx,
        y2: 784,
        stroke: 'var(--sk-pale-strong)',
        'stroke-width': 2
      }));
    }

    // 2. Turbine casing flange bolts (10 bolts around r=68)
    clearNode(el.turbineBolts);
    for (i = 0; i < 10; i++) {
      a = (i / 10) * Math.PI * 2;
      el.turbineBolts.appendChild(makeEl('circle', {
        cx: (278 + Math.cos(a) * 68).toFixed(1),
        cy: (524 + Math.sin(a) * 68).toFixed(1),
        r: 3.3,
        fill: 'var(--sk-card)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 1.8
      }));
    }

    // 3. Hydro-turbine 6 curved runner blades + hub
    clearNode(el.turbineRunner);
    for (i = 0; i < 6; i++) {
      g = makeEl('g', { transform: 'rotate(' + (i * 60) + ')' });
      g.appendChild(makeEl('path', {
        d: 'M -6 -16 C -16 -30, -8 -48, 8 -52 C 14 -53, 18 -47, 13 -42 C 5 -35, 4 -24, 8 -14 Z',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3,
        'stroke-linejoin': 'round'
      }));
      el.turbineRunner.appendChild(g);
    }
    el.turbineRunner.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 21,
      fill: 'var(--sk-blue-band)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 3.5
    }));
    el.turbineRunner.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 10,
      fill: 'var(--sk-pale)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.2
    }));
    el.turbineRunner.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 4.2,
      fill: 'var(--sk-card)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 1.8
    }));

    // 4. Factory 5-spoke flywheel (rim outer r=64, inner r=49, concentric hub)
    clearNode(el.flywheel);
    for (i = 0; i < 5; i++) {
      g = makeEl('g', { transform: 'rotate(' + (i * 72) + ')' });
      g.appendChild(makeEl('path', {
        d: 'M -7 -12 L -4.5 -51 L 4.5 -51 L 7 -12 Z',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-navy)',
        'stroke-width': 3,
        'stroke-linejoin': 'round'
      }));
      el.flywheel.appendChild(g);
    }
    // Outer cast rim annulus using evenodd
    el.flywheel.appendChild(makeEl('path', {
      d: 'M 0 -64 A 64 64 0 1 0 0 64 A 64 64 0 1 0 0 -64 Z M 0 -49 A 49 49 0 1 1 0 49 A 49 49 0 1 1 0 -49 Z',
      fill: 'var(--sk-blue-band)',
      'fill-rule': 'evenodd',
      stroke: 'var(--sk-navy)',
      'stroke-width': 4,
      'stroke-linejoin': 'round'
    }));
    el.flywheel.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 16,
      fill: 'var(--sk-pale-strong)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 3.5
    }));
    el.flywheel.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 6,
      fill: 'var(--sk-card)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.2
    }));

    // 5. Meshing spur gears inside gearbox window (10 teeth & 8 teeth)
    clearNode(el.gear1);
    el.gear1.appendChild(makeEl('path', {
      d: buildGearPath(10, 13.0, 17.2),
      fill: 'var(--sk-blue-mid)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.2,
      'stroke-linejoin': 'round'
    }));
    el.gear1.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 5.0,
      fill: 'var(--sk-card)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2
    }));

    clearNode(el.gear2);
    el.gear2.appendChild(makeEl('path', {
      d: buildGearPath(8, 10.0, 14.2),
      fill: 'var(--sk-blue-band)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.2,
      'stroke-linejoin': 'round'
    }));
    el.gear2.appendChild(makeEl('circle', {
      cx: 0, cy: 0, r: 4.0,
      fill: 'var(--sk-card)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2
    }));

    // 6. Pre-allocate sample dot pools (zero creation in draw)
    clearNode(el.dotsBracket);
    bracketDots = [];
    for (i = 0; i < 9; i++) {
      var bd = makeEl('circle', {
        cx: 1500, cy: Y_CENTER, r: 5.8,
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-card)',
        'stroke-width': 2,
        opacity: 0
      });
      el.dotsBracket.appendChild(bd);
      bracketDots.push(bd);
    }

    clearNode(el.dotsExit);
    exitDots = [];
    for (i = 0; i < 7; i++) {
      var ed = makeEl('circle', {
        cx: 1380, cy: Y_CENTER, r: 5.4,
        fill: 'var(--sk-pale-border)',
        stroke: 'var(--sk-blue-line)',
        'stroke-width': 1.8,
        opacity: 0
      });
      el.dotsExit.appendChild(ed);
      exitDots.push(ed);
    }

    // 7. Pre-allocate 10 funnel sample beads converging up into "One number"
    clearNode(el.funnelBeads);
    funnelBeads = [];
    for (i = 0; i < 10; i++) {
      var fb = makeEl('circle', {
        cx: 1550, cy: 620, r: 5.2,
        fill: 'var(--sk-accent)',
        stroke: 'var(--sk-card)',
        'stroke-width': 1.5,
        opacity: 0
      });
      el.funnelBeads.appendChild(fb);
      funnelBeads.push({
        node: fb,
        phaseOffset: i / 10,
        lane: ((i * 7) % 10) / 9 - 0.5 // spread evenly [-0.5, +0.5] across bracket mouth
      });
    }
  }

  return {
    setup: function (api) {
      var root = api.slide;
      el = {
        grid: root.querySelector('#why-features-grid'),
        turbineBolts: root.querySelector('#why-features-turbine-bolts'),
        turbineRunner: root.querySelector('#why-features-turbine-runner'),
        waterIn: root.querySelector('#why-features-water-in'),
        waterOut: root.querySelector('#why-features-water-out'),
        pulseTurbine: root.querySelector('#why-features-pulse-turbine'),
        pulseFactory: root.querySelector('#why-features-pulse-factory'),
        pulley: root.querySelector('#why-features-pulley'),
        flywheel: root.querySelector('#why-features-flywheel'),
        beltTread: root.querySelector('#why-features-belt-tread'),
        gear1: root.querySelector('#why-features-gear-1'),
        gear2: root.querySelector('#why-features-gear-2'),
        plunger: root.querySelector('#why-features-plunger'),
        cableT: root.querySelector('#why-features-cable-t-pulse'),
        cableF: root.querySelector('#why-features-cable-f-pulse'),
        cableMain: root.querySelector('#why-features-cable-main-pulse'),
        drumLeft: root.querySelector('#why-features-drum-left'),
        drumRight: root.querySelector('#why-features-drum-right'),
        stylusNib: root.querySelector('#why-features-stylus-nib'),
        waveMain: root.querySelector('#why-features-wave-main'),
        waveActive: root.querySelector('#why-features-wave-active'),
        dotsBracket: root.querySelector('#why-features-dots-bracket'),
        dotsExit: root.querySelector('#why-features-dots-exit'),
        exitJawGlow: root.querySelector('#why-features-exit-jaw-glow'),
        funnelBeads: root.querySelector('#why-features-funnel-beads'),
        bar: root.querySelector('#why-features-bar'),
        retraceGroup: root.querySelector('#why-features-retrace-group'),
        retraceClipRect: root.querySelector('#why-features-retrace-clip-rect'),
        retraceFill: root.querySelector('#why-features-retrace-fill'),
        retraceWave: root.querySelector('#why-features-retrace-wave'),
        cursorWrap: root.querySelector('#why-features-cursor-wrap'),
        cursorX: root.querySelector('#why-features-cursor-x'),
        cursorDot: root.querySelector('#why-features-cursor-dot')
      };

      currentStep = 1;
      prevStep = 1;
      buildStaticDetails();
    },

    step: function (n, api) {
      var target = clamp(parseInt(n, 10) || 1, 1, 3);
      if (target !== currentStep) {
        prevStep = currentStep;
        currentStep = target;
      }
    },

    draw: function (api, t, dt) {
      var tStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      var u = smoothstep((t - tStart) / 0.55);

      // Step blend weights (smooth forward/back/jump)
      var prevS2 = prevStep >= 2 ? 1 : 0;
      var currS2 = currentStep >= 2 ? 1 : 0;
      var s2 = prevS2 + (currS2 - prevS2) * u;

      var prevS3 = prevStep >= 3 ? 1 : 0;
      var currS3 = currentStep >= 3 ? 1 : 0;
      var s3 = prevS3 + (currS3 - prevS3) * u;

      var s1Focus = 1 - s2 * 0.6;

      // 1. Hydro-turbine runner & water flow
      var turbDeg = (t * 111.6) % 360;
      el.turbineRunner.setAttribute('transform', 'translate(278, 524) rotate(' + turbDeg.toFixed(2) + ')');
      el.waterIn.setAttribute('stroke-dashoffset', (-(t * 58) % 36).toFixed(2));
      el.waterOut.setAttribute('stroke-dashoffset', (-(t * 52) % 24).toFixed(2));

      // 2. Factory machine flywheel, belt, motor pulley, meshing gears, plunger
      var fwRevPerSec = 0.295;
      var fwDeg = (t * fwRevPerSec * 360) % 360;
      var pulleyDeg = (t * fwRevPerSec * (32 / 20) * 360) % 360;
      el.flywheel.setAttribute('transform', 'translate(842, 514) rotate(' + fwDeg.toFixed(2) + ')');
      el.pulley.setAttribute('transform', 'translate(710, 536) rotate(' + pulleyDeg.toFixed(2) + ')');
      // Belt speed = 0.295 * 2pi * 32 ≈ 59.3 px/s clockwise
      el.beltTread.setAttribute('stroke-dashoffset', (-(t * 59.3) % 20).toFixed(2));

      // Meshing gears: line-of-centers angle phi = atan2(-18, 21) = -40.60 deg
      var gearBase = t * 145;
      var g1Deg = -40.60 + gearBase;
      var g2Deg = (-40.60 + 180 + 22.5) - gearBase * (10 / 8);
      el.gear1.setAttribute('transform', 'translate(938, 501) rotate(' + g1Deg.toFixed(2) + ')');
      el.gear2.setAttribute('transform', 'translate(959, 483) rotate(' + g2Deg.toFixed(2) + ')');

      // Reciprocating plunger locked to factory cam phase
      var plungerY = Math.sin(2 * Math.PI * fwRevPerSec * t) * 9.5;
      el.plunger.setAttribute('transform', 'translate(0, ' + plungerY.toFixed(2) + ')');

      // 3. Signal cable traveling dashes
      el.cableT.setAttribute('stroke-dashoffset', (-(t * 68) % 38).toFixed(2));
      el.cableF.setAttribute('stroke-dashoffset', (-(t * 68) % 38).toFixed(2));
      el.cableMain.setAttribute('stroke-dashoffset', (-(t * 82) % 40).toFixed(2));

      // Subtle sensor pickup rings highlighting active narrative focus
      var breathe = 0.55 + 0.35 * Math.sin(t * 3.8);
      el.pulseTurbine.setAttribute('opacity', (s1Focus * breathe).toFixed(2));
      el.pulseFactory.setAttribute('opacity', (s2 * (1 - s3 * 0.45) * breathe).toFixed(2));

      // 4. Chart paper strip scroll & roller drums
      var gridShift = -((t * V_STRIP) % GRID_PITCH);
      el.grid.setAttribute('transform', 'translate(' + gridShift.toFixed(2) + ', 0)');
      var drumDeg = -((t * V_STRIP / 40) * (180 / Math.PI)) % 360;
      el.drumLeft.setAttribute('transform', 'translate(18, 704) rotate(' + drumDeg.toFixed(2) + ')');
      el.drumRight.setAttribute('transform', 'translate(1902, 704) rotate(' + drumDeg.toFixed(2) + ')');

      // 5. Build continuous waveform path (x=44 to x=1712)
      var dParts = [];
      var x, y;
      for (x = X_WAVE_START; x <= X_PEN; x += 12) {
        y = waveY(x, t);
        dParts.push((x === X_WAVE_START ? 'M ' : 'L ') + x + ' ' + y.toFixed(1));
      }
      var yPen = waveY(X_PEN, t);
      if (x - 12 < X_PEN) {
        dParts.push('L ' + X_PEN + ' ' + yPen.toFixed(1));
      }
      var waveD = dParts.join(' ');
      el.waveMain.setAttribute('d', waveD);
      el.waveActive.setAttribute('d', waveD);

      // Stylus nib tracks live sample at X_PEN
      el.stylusNib.setAttribute('transform', 'translate(' + X_PEN + ', ' + yPen.toFixed(2) + ')');

      // 6. Trailing bracket sample dots + Step 2 exiting trail dots (zero pop at jaw)
      var off = ((t * V_STRIP) % SAMPLE_PITCH + SAMPLE_PITCH) % SAMPLE_PITCH;
      var bi = 0;
      var ei = 0;
      for (var m = 0; m < 16; m++) {
        var sx = X_PEN - off - m * SAMPLE_PITCH;
        if (sx >= BRACKET_LEFT && sx <= BRACKET_RIGHT) {
          if (bi < bracketDots.length) {
            bracketDots[bi].setAttribute('cx', sx.toFixed(1));
            bracketDots[bi].setAttribute('cy', waveY(sx, t).toFixed(1));
            bracketDots[bi].setAttribute('opacity', '1');
            bi++;
          }
        } else if (sx < BRACKET_LEFT && sx >= EXIT_END) {
          if (ei < exitDots.length) {
            var fade = clamp((sx - EXIT_END) / (BRACKET_LEFT - EXIT_END), 0, 1);
            exitDots[ei].setAttribute('cx', sx.toFixed(1));
            exitDots[ei].setAttribute('cy', waveY(sx, t).toFixed(1));
            exitDots[ei].setAttribute('opacity', (fade * s2 * 0.92).toFixed(2));
            ei++;
          }
        }
      }
      while (bi < bracketDots.length) {
        bracketDots[bi].setAttribute('opacity', '0');
        bi++;
      }
      while (ei < exitDots.length) {
        exitDots[ei].setAttribute('opacity', '0');
        ei++;
      }

      // Left jaw shimmer as samples clear in Step 2
      var jawPulse = (0.14 + 0.24 * (0.5 + 0.5 * Math.sin(t * 4.2))) * s2;
      el.exitJawGlow.setAttribute('opacity', jawPulse.toFixed(2));

      // 7. Funnel rising sample beads converging horizontally into single throat
      for (var j = 0; j < funnelBeads.length; j++) {
        var item = funnelBeads[j];
        var prog = ((t * 0.58 + item.phaseOffset) % 1 + 1) % 1;
        var fy = 670 - prog * 102;
        var spreadBottom = 236;
        // Converge tightly toward center to show loss of time ordering
        var spreadTop = 94 * (1 - 0.58 * s2);
        var halfSpread = spreadBottom + (spreadTop - spreadBottom) * prog;
        var fx = 1548 + item.lane * halfSpread;
        var fo = Math.sin(Math.PI * prog) * 0.92;
        item.node.setAttribute('cx', fx.toFixed(1));
        item.node.setAttribute('cy', fy.toFixed(1));
        item.node.setAttribute('opacity', fo.toFixed(2));
      }

      // 8. Compute live RMS of samples inside trailing bracket for rolling plain bar
      var sumSq = 0;
      var nSamples = 18;
      for (var k = 0; k < nSamples; k++) {
        var bx = BRACKET_LEFT + (k / (nSamples - 1)) * (BRACKET_RIGHT - BRACKET_LEFT);
        var bts = t - (X_PEN - bx) / V_STRIP;
        var val = sampleSignal(bts);
        sumSq += val * val;
      }
      var rms = Math.sqrt(sumSq / nSamples);
      var barNorm = clamp((rms - 0.14) / 0.54, 0.20, 0.92);
      el.bar.setAttribute('width', (barNorm * BAR_MAX_W).toFixed(1));

      // 9. Step 3 retracing cursor over past interval [380, 1120]
      el.retraceGroup.setAttribute('opacity', s3.toFixed(2));
      el.cursorWrap.setAttribute('opacity', s3.toFixed(2));
      if (s3 > 0.01) {
        var rPhase = ((t / RETRACE_PERIOD) % 1 + 1) % 1;
        var cx = RETRACE_LEFT + rPhase * (RETRACE_RIGHT - RETRACE_LEFT);
        var scanFade = 1;
        if (rPhase < 0.06) {
          scanFade = rPhase / 0.06;
        } else if (rPhase > 0.92) {
          scanFade = (1 - rPhase) / 0.08;
        }
        el.retraceClipRect.setAttribute('width', Math.max(0, cx - RETRACE_LEFT).toFixed(1));
        el.cursorX.setAttribute('transform', 'translate(' + cx.toFixed(1) + ', 0)');
        el.cursorDot.setAttribute('cy', waveY(cx, t).toFixed(1));
        el.cursorWrap.setAttribute('opacity', (s3 * scanFade).toFixed(2));

        // Build closed ribbon fill path strictly inside [RETRACE_LEFT, RETRACE_RIGHT]
        var rTop = [];
        for (var rx = RETRACE_LEFT; rx <= RETRACE_RIGHT; rx += 14) {
          rTop.push((rx === RETRACE_LEFT ? 'M ' : 'L ') + rx + ' ' + waveY(rx, t).toFixed(1));
        }
        rTop.push('L ' + RETRACE_RIGHT + ' ' + waveY(RETRACE_RIGHT, t).toFixed(1));
        rTop.push('L ' + RETRACE_RIGHT + ' ' + Y_CENTER + ' L ' + RETRACE_LEFT + ' ' + Y_CENTER + ' Z');
        el.retraceFill.setAttribute('d', rTop.join(' '));
        el.retraceWave.setAttribute('d', waveD);
      }
    },

    dispose: function () {
      el = {};
      bracketDots = [];
      exitDots = [];
      funnelBeads = [];
    }
  };
})());

Scene.register('why-crossings', (function () {
  var CROSSINGS = [1188, 1256, 1318, 1364, 1412, 1458, 1510, 1564, 1622, 1676, 1736, 1794];
  var ARCH_AMPS = [-20, 30, -42, 48, -44, 46, -36, 38, -30, 24, -22];
  var X_START = 1152;
  var X_END = 1832;
  var Y_CENTER = 724;
  var SWEEP_PERIOD = 7.5;

  // Voice source (driver mouth) to roof microphone midpoint
  var MOUTH_X = 472;
  var MOUTH_Y = 438;
  var MIC_X = 926;
  var MIC_Y = 330;
  var VOICE_DX = MIC_X - MOUTH_X;
  var VOICE_DY = MIC_Y - MOUTH_Y;
  var VOICE_DIST = Math.sqrt(VOICE_DX * VOICE_DX + VOICE_DY * VOICE_DY);
  var VOICE_ANG = Math.atan2(VOICE_DY, VOICE_DX);

  var currentStep = 1;
  var els = null;

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function waveY(x) {
    if (x <= CROSSINGS[0]) {
      var u0 = clamp((x - X_START) / (CROSSINGS[0] - X_START), 0, 1);
      return Y_CENTER - 16 * Math.cos(0.5 * Math.PI * u0);
    }
    if (x >= CROSSINGS[CROSSINGS.length - 1]) {
      var uLast = clamp((x - CROSSINGS[CROSSINGS.length - 1]) / (X_END - CROSSINGS[CROSSINGS.length - 1]), 0, 1);
      return Y_CENTER - 16 * Math.sin(0.5 * Math.PI * uLast);
    }
    for (var i = 0; i < ARCH_AMPS.length; i++) {
      if (x >= CROSSINGS[i] && x <= CROSSINGS[i + 1]) {
        var u = (x - CROSSINGS[i]) / (CROSSINGS[i + 1] - CROSSINGS[i]);
        return Y_CENTER - ARCH_AMPS[i] * Math.sin(Math.PI * u);
      }
    }
    return Y_CENTER;
  }

  function arcPath(cx, cy, r, aStart, aEnd) {
    var x1 = cx + r * Math.cos(aStart);
    var y1 = cy + r * Math.sin(aStart);
    var x2 = cx + r * Math.cos(aEnd);
    var y2 = cy + r * Math.sin(aEnd);
    return 'M ' + x1.toFixed(1) + ' ' + y1.toFixed(1) +
      ' A ' + r.toFixed(1) + ' ' + r.toFixed(1) + ' 0 0 1 ' +
      x2.toFixed(1) + ' ' + y2.toFixed(1);
  }

  return {
    setup: function (api) {
      var root = api.slide;
      function q(id) {
        return root.querySelector('#why-crossings-' + id);
      }

      var wavefronts = [];
      for (var i = 0; i < 6; i++) {
        wavefronts.push(q('wf-' + i));
      }

      var rainSide = [];
      var rainFront = [];
      for (var r = 0; r < 8; r++) {
        rainSide.push({
          el: q('rs-' + r),
          x0: 190 + (r * 49) % 360,
          y0: 276 + (r * 73) % 240,
          speed: 135 + (r % 3) * 28,
          len: 38 + (r % 2) * 8
        });
        rainFront.push({
          el: q('rf-' + r),
          x0: 760 + (r * 37) % 220,
          y0: 274 + (r * 61) % 230,
          speed: 145 + (r % 3) * 24,
          len: 40 + (r % 2) * 8
        });
      }

      var drops = [];
      var dropSeeds = [
        ['rd-0', 204, 290, 240, 14],
        ['rd-1', 310, 296, 236, 11],
        ['rd-2', 462, 292, 242, 16],
        ['rd-3', 534, 300, 232, 12],
        ['rfd-0', 892, 290, 236, 15],
        ['rfd-1', 942, 296, 230, 13],
        ['rfd-2', 826, 304, 224, 17],
        ['rfd-3', 912, 292, 236, 12]
      ];
      for (var d = 0; d < dropSeeds.length; d++) {
        drops.push({
          el: q(dropSeeds[d][0]),
          x: dropSeeds[d][1],
          yMin: dropSeeds[d][2],
          span: dropSeeds[d][3],
          speed: dropSeeds[d][4],
          phase: d * 1.7
        });
      }

      var ticks = [];
      var rings = [];
      for (var k = 0; k < CROSSINGS.length; k++) {
        ticks.push(q('tick-' + k));
        rings.push(q('ring-' + k));
      }

      els = {
        torso: q('driver-torso'),
        armNear: q('driver-arm-near'),
        wheelTurn: q('wheel-turn'),
        mouthCavity: q('mouth-cavity'),
        mouthUpper: q('mouth-upper'),
        mouthLower: q('mouth-lower'),
        wavefronts: wavefronts,
        mem1: q('mic-mem1'),
        mem2: q('mic-mem2'),
        spatialArc: q('spatial-arc'),
        rainSide: rainSide,
        rainFront: rainFront,
        drops: drops,
        traceClipRect: q('trace-clip-rect'),
        cursorLine: q('cursor-line'),
        cursorTop: q('cursor-top'),
        cursorBot: q('cursor-bot'),
        cursorDot: q('cursor-dot'),
        ticksGroup: q('strip-ticks'),
        ticks: ticks,
        rings: rings,
        crossingLabel: q('crossing-label')
      };
    },

    step: function (n) {
      currentStep = n < 1 ? 1 : n;
    },

    draw: function (api, t) {
      if (!els) return;

      // 1. Quiet background motion: rain streaks & sliding droplets
      var i, item, span, prog, x1, y1;
      for (i = 0; i < els.rainSide.length; i++) {
        item = els.rainSide[i];
        span = 310;
        prog = ((t * item.speed + item.y0) % span);
        y1 = 260 + prog;
        x1 = item.x0 - prog * 0.36;
        if (item.el) {
          item.el.setAttribute('x1', x1.toFixed(1));
          item.el.setAttribute('y1', y1.toFixed(1));
          item.el.setAttribute('x2', (x1 - item.len * 0.36).toFixed(1));
          item.el.setAttribute('y2', (y1 + item.len).toFixed(1));
        }
      }
      for (i = 0; i < els.rainFront.length; i++) {
        item = els.rainFront[i];
        span = 300;
        prog = ((t * item.speed + item.y0) % span);
        y1 = 258 + prog;
        x1 = item.x0 - prog * 0.36;
        if (item.el) {
          item.el.setAttribute('x1', x1.toFixed(1));
          item.el.setAttribute('y1', y1.toFixed(1));
          item.el.setAttribute('x2', (x1 - item.len * 0.36).toFixed(1));
          item.el.setAttribute('y2', (y1 + item.len).toFixed(1));
        }
      }
      for (i = 0; i < els.drops.length; i++) {
        item = els.drops[i];
        var dy = ((t * item.speed + item.phase * 31) % item.span);
        if (item.el) {
          item.el.setAttribute('cy', (item.yMin + dy).toFixed(1));
        }
      }

      // 2. Subtle driver breathing & gentle steering micro-motion
      var breath = Math.sin(t * 1.45);
      if (els.torso) {
        els.torso.setAttribute('transform', 'translate(0 ' + (-1.8 * breath).toFixed(2) + ')');
      }
      var steer = Math.sin(t * 0.72) * 1.4 + Math.sin(t * 1.9) * 0.5;
      if (els.wheelTurn) {
        els.wheelTurn.setAttribute('transform', 'rotate(' + steer.toFixed(2) + ' 662 586)');
      }
      if (els.armNear) {
        els.armNear.setAttribute('transform', 'translate(' + (steer * 0.5).toFixed(2) + ' ' + (-1.2 * breath).toFixed(2) + ')');
      }

      // 3. Driver mouth opening and closing gently in natural speech rhythm
      var speech = 0.5 + 0.32 * Math.sin(t * 5.2) + 0.18 * Math.sin(t * 8.7 + 0.9);
      speech = clamp(speech, 0.08, 1);
      var openPx = 2.0 + speech * 7.5;
      var midY = 439;
      if (els.mouthCavity) {
        els.mouthCavity.setAttribute(
          'd',
          'M 446 ' + (midY - openPx * 0.45).toFixed(1) +
          ' Q 457 ' + (midY - openPx * 0.65).toFixed(1) + ' 464 ' + (midY - openPx * 0.15).toFixed(1) +
          ' Q 457 ' + (midY + openPx * 0.85).toFixed(1) + ' 446 ' + (midY + openPx * 0.35).toFixed(1) + ' Z'
        );
      }
      if (els.mouthUpper) {
        els.mouthUpper.setAttribute(
          'd',
          'M 444 ' + (midY - openPx * 0.42).toFixed(1) +
          ' Q 456 ' + (midY - openPx * 0.72).toFixed(1) + ' 465 ' + (midY - openPx * 0.18).toFixed(1)
        );
      }
      if (els.mouthLower) {
        els.mouthLower.setAttribute(
          'd',
          'M 446 ' + (midY + openPx * 0.35).toFixed(1) +
          ' Q 456 ' + (midY + openPx * 0.92).toFixed(1) + ' 464 ' + (midY + openPx * 0.25).toFixed(1)
        );
      }

      // 4. Curved sound fronts propagating from mouth to two-capsule roof microphone
      var wfCount = els.wavefronts.length;
      var wfRate = 0.38; // fronts traverse full path in ~2.63 s
      var arrival1 = 0;
      var arrival2 = 0;

      for (i = 0; i < wfCount; i++) {
        var f = (t * wfRate + i / wfCount) % 1;
        var r = 34 + f * (VOICE_DIST - 10);
        // Half-angle narrows gently as fronts travel cleanly through cabin
        var halfAng = 0.24 - f * 0.09;
        var op;
        if (f < 0.10) {
          op = f / 0.10;
        } else if (f > 0.86) {
          op = (1 - f) / 0.14;
        } else {
          op = 1;
        }
        var el = els.wavefronts[i];
        if (el) {
          el.setAttribute('d', arcPath(MOUTH_X, MOUTH_Y, r, VOICE_ANG - halfAng, VOICE_ANG + halfAng));
          el.setAttribute('opacity', (op * 0.88).toFixed(3));
          // Subtle accent tint right as a front passes the microphone capsules
          var nearMic = f > 0.76 && f < 0.98;
          el.setAttribute('stroke', nearMic ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
        }
        // Compute arrival phase at capsule 1 (r ~ 444) and capsule 2 (r ~ 496)
        var d1 = Math.abs(f - 0.84);
        var d2 = Math.abs(f - 0.93);
        if (d1 < 0.08) arrival1 = Math.max(arrival1, 1 - d1 / 0.08);
        if (d2 < 0.08) arrival2 = Math.max(arrival2, 1 - d2 / 0.08);
      }

      // 5. Microphone capsule membranes flexing with slight inter-capsule delay
      var flex1 = Math.sin(t * 20) * (1.2 + arrival1 * 5.2);
      var flex2 = Math.sin(t * 20 - 1.15) * (1.2 + arrival2 * 5.2);
      if (els.mem1) {
        els.mem1.setAttribute('d', 'M 885 330 Q 899 ' + (330 - flex1).toFixed(1) + ' 913 330');
      }
      if (els.mem2) {
        els.mem2.setAttribute('d', 'M 939 330 Q 953 ' + (330 - flex2).toFixed(1) + ' 967 330');
      }
      if (els.spatialArc) {
        var arcW = 4.2 + 1.0 * Math.max(arrival1, arrival2);
        els.spatialArc.setAttribute('stroke-width', arcW.toFixed(2));
      }

      // 6. Signal strip reading cursor moving evenly right (continuous across steps)
      var sweepPhase = (t % SWEEP_PERIOD) / SWEEP_PERIOD;
      var cursorX = X_START + sweepPhase * (X_END - X_START);
      var cursorY = waveY(cursorX);

      if (els.traceClipRect) {
        els.traceClipRect.setAttribute('width', Math.max(0, cursorX - 1142).toFixed(1));
      }
      if (els.cursorLine) {
        els.cursorLine.setAttribute('x1', cursorX.toFixed(1));
        els.cursorLine.setAttribute('x2', cursorX.toFixed(1));
      }
      if (els.cursorTop) {
        els.cursorTop.setAttribute(
          'points',
          (cursorX - 8).toFixed(1) + ',656 ' + (cursorX + 8).toFixed(1) + ',656 ' + cursorX.toFixed(1) + ',666'
        );
      }
      if (els.cursorBot) {
        els.cursorBot.setAttribute(
          'points',
          (cursorX - 8).toFixed(1) + ',788 ' + (cursorX + 8).toFixed(1) + ',788 ' + cursorX.toFixed(1) + ',778'
        );
      }
      if (els.cursorDot) {
        els.cursorDot.setAttribute('cx', cursorX.toFixed(1));
        els.cursorDot.setAttribute('cy', cursorY.toFixed(1));
      }

      // 7. Step 2: crossing ticks drop at every true zero crossing & Crossing cue label appears
      if (currentStep < 2) {
        if (els.ticksGroup) els.ticksGroup.setAttribute('opacity', '0');
        if (els.crossingLabel) els.crossingLabel.setAttribute('opacity', '0');
      } else {
        var dtStep = Math.max(0, t - (api.stepStarted || 0));
        var labelOp = clamp(dtStep / 0.35, 0, 1);
        if (els.ticksGroup) els.ticksGroup.setAttribute('opacity', '1');
        if (els.crossingLabel) els.crossingLabel.setAttribute('opacity', labelOp.toFixed(3));

        var hasCompletedSweep = dtStep >= SWEEP_PERIOD;
        for (i = 0; i < CROSSINGS.length; i++) {
          var cx = CROSSINGS[i];
          var tickEl = els.ticks[i];
          var ringEl = els.rings[i];
          var dist = cursorX - cx;

          var tickOp = 0;
          var dropScale = 0;
          var ringOp = 0;
          var ringR = 8;

          if (dist >= 0) {
            // Cursor has passed this crossing in the current sweep
            var dropProg = clamp(dist / 26, 0, 1);
            tickOp = 1;
            dropScale = 0.25 + 0.75 * dropProg;
            if (dist < 42) {
              var pulse = 1 - dist / 42;
              ringOp = pulse * 0.85;
              ringR = 7 + (1 - pulse) * 11;
            }
          } else if (hasCompletedSweep) {
            // Visible from prior sweep, ready to pulse again when cursor arrives
            tickOp = 0.78;
            dropScale = 1;
          }

          if (tickEl) {
            tickEl.setAttribute('opacity', tickOp.toFixed(3));
            tickEl.setAttribute(
              'transform',
              'translate(0 ' + (Y_CENTER * (1 - dropScale)).toFixed(1) + ') scale(1 ' + dropScale.toFixed(3) + ')'
            );
          }
          if (ringEl) {
            ringEl.setAttribute('opacity', ringOp.toFixed(3));
            ringEl.setAttribute('r', ringR.toFixed(1));
          }
        }
      }
    },

    dispose: function () {
      els = null;
    }
  };
})());

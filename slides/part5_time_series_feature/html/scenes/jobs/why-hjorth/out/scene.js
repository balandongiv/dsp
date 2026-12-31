Scene.register('why-hjorth', (function () {
  'use strict';

  var PLOT_LEFT = 826;
  var PLOT_RIGHT = 1468;
  var PLOT_WIDTH = 642;
  var PLOT_TOP = 562;
  var PLOT_HEIGHT = 268;
  var SWEEP_PERIOD = 8.5;
  var WIPE_GAP = 16;
  var WINDOW_PX = 76;
  var TIME_OFFSET = 3.04;
  var SAMPLES = 108;
  var CH_COUNT = 6;
  var CH_Y = [582.5, 627.5, 672.5, 717.5, 762.5, 807.5];

  var refs = null;
  var currentStep = 1;
  var lastEpoch = -99999;

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function easeOutCubic(u) {
    var inv = 1 - clamp(u, 0, 1);
    return 1 - inv * inv * inv;
  }

  function smoothstep(u) {
    var c = clamp(u, 0, 1);
    return c * c * (3 - 2 * c);
  }

  // Six distinct, calm, unscaled physiological-style background waveforms (no spikes/seizure)
  function waveOffset(ch, s) {
    switch (ch) {
      case 0:
        return 11.2 * Math.sin(1.45 * s + 0.30) +
                3.6 * Math.sin(2.90 * s + 1.15) +
                1.8 * Math.cos(0.72 * s + 0.10);
      case 1:
        return (8.4 + 3.2 * Math.sin(0.58 * s + 0.40)) * Math.sin(4.15 * s + 0.90) +
                2.0 * Math.sin(1.32 * s + 0.50);
      case 2:
        return 9.0 * Math.sin(2.55 * s + 0.12) +
               4.5 * Math.sin(5.15 * s + 1.72) +
               2.4 * Math.cos(1.18 * s + 0.55) +
               1.5 * Math.sin(7.80 * s + 2.35);
      case 3:
        return 8.4 * Math.sin(1.92 * s + 2.10) -
               3.5 * Math.sin(3.84 * s + 4.20) +
               2.6 * Math.sin(6.50 * s + 0.65);
      case 4:
        return 12.2 * Math.sin(1.12 * s + 1.40) +
                3.0 * Math.sin(2.28 * s + 0.25) +
                1.8 * Math.cos(3.35 * s + 2.80);
      case 5:
        return 4.5 * Math.sin(8.20 * s + 0.50) +
               2.6 * Math.sin(11.65 * s + 1.90) +
               2.0 * Math.sin(2.10 * s + 3.10);
      default:
        return 0;
    }
  }

  function waveY(ch, absTime) {
    return CH_Y[ch] + waveOffset(ch, absTime);
  }

  function buildChannelPath(ch, epoch) {
    var baseTime = epoch * SWEEP_PERIOD;
    var parts = new Array(SAMPLES + 1);
    for (var i = 0; i <= SAMPLES; i++) {
      var u = i / SAMPLES;
      var x = PLOT_LEFT + u * PLOT_WIDTH;
      var y = waveY(ch, baseTime + u * SWEEP_PERIOD);
      parts[i] = (i === 0 ? 'M' : 'L') + x.toFixed(1) + ' ' + y.toFixed(1);
    }
    return parts.join('');
  }

  function syncEpochPaths(epoch) {
    if (!refs || epoch === lastEpoch) return;
    lastEpoch = epoch;
    for (var ch = 0; ch < CH_COUNT; ch++) {
      refs.freshPaths[ch].setAttribute('d', buildChannelPath(ch, epoch));
      refs.prevPaths[ch].setAttribute('d', buildChannelPath(ch, epoch - 1));
    }
  }

  function breathLevel(t) {
    var p = (((t % 4.4) + 4.4) % 4.4) / 4.4;
    if (p < 0.42) {
      return 0.5 - 0.5 * Math.cos(Math.PI * (p / 0.42));
    }
    return 0.5 + 0.5 * Math.cos(Math.PI * ((p - 0.42) / 0.58));
  }

  function blinkLevel(t) {
    var p1 = ((t + 1.45) % 4.7 + 4.7) % 4.7;
    var b = 0;
    if (p1 < 0.24) {
      b = p1 < 0.085 ? p1 / 0.085 : Math.max(0, 1 - (p1 - 0.085) / 0.155);
    }
    var p2 = ((t + 1.45) % 14.1 + 14.1) % 14.1;
    if (p2 > 0.34 && p2 < 0.56) {
      var u = p2 - 0.34;
      var b2 = u < 0.08 ? u / 0.08 : Math.max(0, 1 - (u - 0.08) / 0.14);
      if (b2 > b) b = b2;
    }
    return smoothstep(b);
  }

  function buildStep2Geometry(tau, epoch, cursorX) {
    var winL = Math.max(PLOT_LEFT, cursorX - WINDOW_PX);
    var winW = Math.max(0, cursorX - winL);
    var baseTime = epoch * SWEEP_PERIOD;
    var wx = winL + winW * 0.5;
    var spreadSegs = [];
    var slopeSegs = [];
    var eps = 0.015;
    var pxPerSec = PLOT_WIDTH / SWEEP_PERIOD;
    var halfLen = 17;

    for (var ch = 0; ch < CH_COUNT; ch++) {
      // Spread whisker: exact local min-to-max within the sliding window behind cursor
      if (winW >= 16) {
        var minY = 9999;
        var maxY = -9999;
        var nSamples = 16;
        for (var k = 0; k <= nSamples; k++) {
          var sx = winL + (k / nSamples) * winW;
          var st = baseTime + ((sx - PLOT_LEFT) / PLOT_WIDTH) * SWEEP_PERIOD;
          var sy = waveY(ch, st);
          if (sy < minY) minY = sy;
          if (sy > maxY) maxY = sy;
        }
        var wxS = wx.toFixed(1);
        var minS = minY.toFixed(1);
        var maxS = maxY.toFixed(1);
        spreadSegs.push(
          'M' + wxS + ' ' + minS + 'V' + maxS +
          'M' + (wx - 5.5).toFixed(1) + ' ' + minS + 'H' + (wx + 5.5).toFixed(1) +
          'M' + (wx - 5.5).toFixed(1) + ' ' + maxS + 'H' + (wx + 5.5).toFixed(1)
        );
      }

      // Slope tangent tick at live cursor crossing: visual speed of change
      var cy = waveY(ch, tau);
      var dyDx = (waveY(ch, tau + eps) - waveY(ch, tau - eps)) / (2 * eps * pxPerSec);
      var norm = Math.sqrt(1 + dyDx * dyDx);
      var dx = halfLen / norm;
      var dy = (halfLen * dyDx) / norm;
      slopeSegs.push(
        'M' + (cursorX - dx).toFixed(1) + ' ' + (cy - dy).toFixed(1) +
        'L' + (cursorX + dx).toFixed(1) + ' ' + (cy + dy).toFixed(1)
      );
    }

    return {
      winL: winL,
      winW: winW,
      spreadD: spreadSegs.join(''),
      slopeD: slopeSegs.join('')
    };
  }

  function renderFrame(t, stepStart) {
    if (!refs) return;

    var tau = Math.max(0, t) + TIME_OFFSET;
    var epoch = Math.floor(tau / SWEEP_PERIOD);
    var u = (tau - epoch * SWEEP_PERIOD) / SWEEP_PERIOD;
    var cursorX = PLOT_LEFT + u * PLOT_WIDTH;

    syncEpochPaths(epoch);

    // Wipe clipping windows
    refs.clipFresh.setAttribute('width', (cursorX - PLOT_LEFT).toFixed(1));
    var prevStart = Math.min(PLOT_RIGHT, cursorX + WIPE_GAP);
    refs.clipPrev.setAttribute('x', prevStart.toFixed(1));
    refs.clipPrev.setAttribute('width', Math.max(0, PLOT_RIGHT - prevStart).toFixed(1));

    // Synchronized shared orange cursor + 6 intersection dots
    refs.cursor.setAttribute('transform', 'translate(' + cursorX.toFixed(2) + ' 0)');
    for (var ch = 0; ch < CH_COUNT; ch++) {
      refs.dots[ch].setAttribute('cy', waveY(ch, tau).toFixed(2));
    }

    // Step 2: trailing time-domain window, local spread whiskers, and slope tangents
    if (currentStep >= 2) {
      var s2 = easeOutCubic((t - stepStart) / 0.65);
      if (s2 > 0.002) {
        var geo = buildStep2Geometry(tau, epoch, cursorX);
        refs.step2Group.setAttribute('visibility', 'visible');
        refs.step2Group.setAttribute('opacity', s2.toFixed(3));
        refs.winBand.setAttribute('x', geo.winL.toFixed(1));
        refs.winBand.setAttribute('width', geo.winW.toFixed(1));
        refs.winEdge.setAttribute('x1', geo.winL.toFixed(1));
        refs.winEdge.setAttribute('x2', geo.winL.toFixed(1));
        refs.spreadPath.setAttribute('d', geo.spreadD);
        refs.slopePath.setAttribute('d', geo.slopeD);
      } else {
        refs.step2Group.setAttribute('visibility', 'hidden');
        refs.step2Group.setAttribute('opacity', '0');
      }
      // Gentle emphasis on the 3 Hjorth slots bracket during step 2 (stays blue)
      var capGlow = 0.5 + 0.5 * Math.sin(t * 2.2);
      refs.threeCap.setAttribute('stroke-width', (3.2 + 1.4 * s2 + 0.6 * s2 * capGlow).toFixed(2));
    } else {
      refs.step2Group.setAttribute('visibility', 'hidden');
      refs.step2Group.setAttribute('opacity', '0');
      refs.threeCap.setAttribute('stroke-width', '3.2');
    }

    // Natural resting breathing (torso/shoulders + gently lagged head & cable micro-sway)
    var bBody = breathLevel(t);
    var bHead = breathLevel(t - 0.28);
    var scaleY = 1 + 0.009 * bBody;
    var bodyTy = -1.6 * bBody;
    refs.body.setAttribute(
      'transform',
      'translate(310 848) scale(1 ' + scaleY.toFixed(4) + ') translate(-310 ' + (-848 + bodyTy).toFixed(2) + ')'
    );
    refs.head.setAttribute(
      'transform',
      'translate(0 ' + (-1.7 * bHead).toFixed(2) + ') rotate(' + (0.48 * bHead).toFixed(3) + ' 328 532)'
    );
    refs.wireBundle.setAttribute(
      'transform',
      'translate(' + (-0.5 * bHead).toFixed(2) + ' ' + (-1.1 * bHead).toFixed(2) + ') rotate(' + (0.38 * bHead).toFixed(3) + ' 520 492)'
    );

    // Calm occasional eye blink (with periodic double blink)
    var blink = blinkLevel(t);
    refs.eyelid.setAttribute('transform', 'translate(0 ' + (14.5 * blink).toFixed(2) + ')');
    refs.lash.setAttribute('transform', 'translate(0 ' + (7.8 * blink).toFixed(2) + ')');

    // Trunk cable live electrical flow pulses (headbox -> recorder)
    var dashOff = -((tau * 48) % 30);
    refs.trunkPulse.setAttribute('stroke-dashoffset', dashOff.toFixed(2));

    // Mechanical chart-feed roller rotating steadily with the sweep
    var rollerDeg = ((tau * 42) % 360 + 360) % 360;
    refs.roller.setAttribute('transform', 'rotate(' + rollerDeg.toFixed(2) + ' 1862 618)');

    // Quiet status LEDs on headbox & recorder
    var hbPulse = 0.48 + 0.52 * (0.5 + 0.5 * Math.sin(t * 2.1));
    var recPulse = 0.65 + 0.35 * (0.5 + 0.5 * Math.sin(t * 1.4 + 0.9));
    refs.hbLed.setAttribute('opacity', hbPulse.toFixed(2));
    refs.recLed.setAttribute('opacity', recPulse.toFixed(2));
  }

  return {
    setup: function (api) {
      var root = api.slide;
      var q = function (id) { return root.querySelector('#' + id); };

      var freshPaths = [];
      var prevPaths = [];
      var dots = [];
      for (var ch = 0; ch < CH_COUNT; ch++) {
        freshPaths.push(q('why-hjorth-fresh-' + ch));
        prevPaths.push(q('why-hjorth-prev-' + ch));
        dots.push(q('why-hjorth-dot-' + ch));
      }

      refs = {
        clipFresh: q('why-hjorth-clip-fresh-rect'),
        clipPrev: q('why-hjorth-clip-prev-rect'),
        freshPaths: freshPaths,
        prevPaths: prevPaths,
        cursor: q('why-hjorth-cursor'),
        dots: dots,
        step2Group: q('why-hjorth-step2-overlays'),
        winBand: q('why-hjorth-window-band'),
        winEdge: q('why-hjorth-window-edge'),
        spreadPath: q('why-hjorth-spread-path'),
        slopePath: q('why-hjorth-slope-path'),
        threeCap: q('why-hjorth-three-cap'),
        body: q('why-hjorth-person-body'),
        head: q('why-hjorth-head'),
        wireBundle: q('why-hjorth-wire-bundle'),
        eyelid: q('why-hjorth-eyelid'),
        lash: q('why-hjorth-lash'),
        trunkPulse: q('why-hjorth-trunk-pulse'),
        roller: q('why-hjorth-roller'),
        hbLed: q('why-hjorth-hb-led'),
        recLed: q('why-hjorth-rec-led')
      };

      currentStep = 1;
      lastEpoch = -99999;
      renderFrame(0, 0);
    },

    step: function (n, api) {
      currentStep = clamp(Math.floor(n || 1), 1, 2);
      var t = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      if (currentStep === 1 && refs) {
        refs.step2Group.setAttribute('visibility', 'hidden');
        refs.step2Group.setAttribute('opacity', '0');
        refs.threeCap.setAttribute('stroke-width', '3.2');
      } else {
        renderFrame(t, t);
      }
    },

    draw: function (api, t) {
      var stepStart = (api && typeof api.stepStarted === 'number') ? api.stepStarted : 0;
      renderFrame(t, stepStart);
    },

    dispose: function () {
      refs = null;
      lastEpoch = -99999;
    }
  };
}()));

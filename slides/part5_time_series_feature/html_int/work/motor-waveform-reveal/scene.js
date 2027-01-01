Scene.register('motor-waveform-reveal', {
  _state: null,

  setup(api) {
    var slide = api && api.slide ? api.slide : document;
    var NS = 'http://www.w3.org/2000/svg';
    var ID = 'motor-waveform-reveal-';

    function q(suffix) {
      return slide.querySelector('#' + ID + suffix);
    }

    function el(tag, attrs, parent) {
      var node = document.createElementNS(NS, tag);
      if (attrs) {
        for (var k in attrs) {
          if (Object.prototype.hasOwnProperty.call(attrs, k)) {
            node.setAttribute(k, String(attrs[k]));
          }
        }
      }
      if (parent) parent.appendChild(node);
      return node;
    }

    function clamp(v, lo, hi) {
      return v < lo ? lo : v > hi ? hi : v;
    }

    function easeOutCubic(u) {
      var x = clamp(u, 0, 1);
      var inv = 1 - x;
      return 1 - inv * inv * inv;
    }

    // Geometry constants from scene.svg.js
    var BEARING_CX = 252;
    var BEARING_CY = 508;
    var SCOPE_X0 = 572;
    var SCOPE_W = 636;
    var SCOPE_HALF_H = 40;
    var SCOPE_RANGE = 18;
    var Y0_HEALTHY = 396;
    var Y0_EARLY = 488;
    var Y0_CLIPPED = 580;
    var COL_PX = 2;

    var INSET_X0 = 1350;
    var INSET_W = 190;
    var INSET_Y0 = 488;
    var INSET_HALF_H = 120;
    var INSET_RANGE = 40;
    var WIN_LEN = 200; // 1 exact ball-pass period = 200 samples
    var WIN_PRE = 16;  // calm samples shown before ring-down onset

    // Kinematics: shaft turns CW once per 2 s; cage at 0.42× shaft speed.
    // 8 balls -> 45 deg/ball-pass; each ball pass advances exactly 200 samples.
    var SHAFT_DEG_PER_SEC = 180;
    var CAGE_RATIO = 0.42;
    var CAGE_DEG_PER_SEC = SHAFT_DEG_PER_SEC * CAGE_RATIO; // 75.6 deg/s
    var BALL_STEP_DEG = 45;
    var SAMPLES_PER_BALL_PASS = 200;
    var SAMPLES_PER_SEC = (CAGE_DEG_PER_SEC / BALL_STEP_DEG) * SAMPLES_PER_BALL_PASS; // 336 samples/s
    var FIRST_BURST_SAMPLE = 50;
    var FEED_DURATION = 1.4; // s to feed the inset burst left-to-right in step 3
    var STEP_FADE = 0.45;

    // Locate SVG elements
    var shaftEl = q('shaft');
    var cageEl = q('cage');
    var notchEl = q('notch');
    var notchFlashEl = q('notch-flash');
    var sensorCableEl = q('sensor-cable');
    var signalPulseEl = q('signal-pulse');

    var timeAxisEl = q('time-axis');
    var scopeHealthyEl = q('scope-healthy');
    var scopeEarlyEl = q('scope-early');
    var scopeClippedEl = q('scope-clipped');
    var traceHealthyEl = q('trace-healthy');
    var traceEarlyEl = q('trace-early');
    var traceClippedEl = q('trace-clipped');
    var cursorHealthyEl = q('cursor-healthy');
    var marksEarlyEl = q('marks-early');
    var marksClippedEl = q('marks-clipped');

    var railsBandEl = q('rails-band-scope3');
    var railsScope3El = q('rails-scope3');
    var railLeaderScopeEl = q('rail-leader-scope');
    var railLeaderInsetEl = q('rail-leader-inset');
    var railLabelEl = q('rail-label');

    var insetWrapEl = q('inset-wrap');
    var insetBracketEl = q('inset-bracket');
    var zoomConeEl = q('zoom-cone');

    var cableLen = 0;
    if (sensorCableEl && typeof sensorCableEl.getTotalLength === 'function') {
      try {
        cableLen = sensorCableEl.getTotalLength();
      } catch (e) {
        cableLen = 0;
      }
    }

    // Signals check (no invented fallback data)
    var hasSignals =
      typeof Signals !== 'undefined' &&
      Signals &&
      Signals.healthy && Signals.healthy.length > 0 &&
      Signals.early && Signals.early.length > 0 &&
      Signals.strong && Signals.strong.length > 0 &&
      Signals.clipped && Signals.clipped.length > 0;

    var N = hasSignals ? Signals.healthy.length : 10000;

    // Mapping functions (shared by paths, marks, cursors, rails)
    function xScope(sample) {
      return SCOPE_X0 + (sample / N) * SCOPE_W;
    }

    function yScope(val, yZero) {
      return yZero - val * (SCOPE_HALF_H / SCOPE_RANGE);
    }

    function xInset(idx) {
      return INSET_X0 + (idx / (WIN_LEN - 1)) * INSET_W;
    }

    function yInset(val) {
      return INSET_Y0 - val * (INSET_HALF_H / INSET_RANGE);
    }

    // Double-length min/max envelope path (exact 2 px columns, zero skipped samples)
    function buildScrollingEnvelope(arr, yZero) {
      var len = arr.length;
      var colsPerPeriod = Math.floor(SCOPE_W / COL_PX);
      var colW = SCOPE_W / colsPerPeriod;
      var totalCols = colsPerPeriod * 2;
      var parts = new Array(totalCols);
      for (var c = 0; c < totalCols; c++) {
        var cMod = c % colsPerPeriod;
        var s0 = Math.floor((cMod * len) / colsPerPeriod);
        var s1 = Math.floor(((cMod + 1) * len) / colsPerPeriod);
        if (s1 <= s0) s1 = s0 + 1;
        var mn = arr[s0];
        var mx = mn;
        for (var s = s0 + 1; s < s1 && s < len; s++) {
          var v = arr[s];
          if (v < mn) mn = v;
          if (v > mx) mx = v;
        }
        var x = (SCOPE_X0 + (c + 0.5) * colW).toFixed(1);
        var yTop = yScope(mx, yZero).toFixed(1);
        var yBot = yScope(mn, yZero).toFixed(1);
        parts[c] = (c === 0 ? 'M' : 'L') + x + ' ' + yTop + 'L' + x + ' ' + yBot;
      }
      return parts;
    }

    // Build repeating 200-sample notch-pass marks inside a scope clip group
    function buildMarks(groupEl, yZero) {
      if (!groupEl) return;
      while (groupEl.firstChild) groupEl.removeChild(groupEl.firstChild);
      var yTop = yZero - SCOPE_HALF_H;
      var yBot = yZero + SCOPE_HALF_H;
      var guideParts = [];
      var tickParts = [];
      for (var s = FIRST_BURST_SAMPLE; s < N * 2; s += SAMPLES_PER_BALL_PASS) {
        var xs = xScope(s).toFixed(1);
        guideParts.push('M' + xs + ' ' + yTop + 'V' + (yBot - 10));
        tickParts.push('M' + xs + ' ' + (yBot - 10) + 'V' + yBot);
      }
      el('path', {
        d: guideParts.join(''),
        fill: 'none',
        stroke: 'var(--sk-pale-border)',
        'stroke-width': '1.2',
        opacity: '0.55',
      }, groupEl);
      el('path', {
        d: tickParts.join(''),
        fill: 'none',
        stroke: 'var(--sk-accent)',
        'stroke-width': '2',
        opacity: '0.6',
      }, groupEl);
    }

    // Exact whole-record feature computation (K = 3 for normal distribution)
    function computeFeatures(arr) {
      var len = arr.length;
      var sum = 0;
      var sumSq = 0;
      var maxAbs = 0;
      for (var i = 0; i < len; i++) {
        var v = arr[i];
        sum += v;
        sumSq += v * v;
        var a = v < 0 ? -v : v;
        if (a > maxAbs) maxAbs = a;
      }
      var mean = sum / len;
      var m2 = 0;
      var m4 = 0;
      for (var j = 0; j < len; j++) {
        var d = arr[j] - mean;
        var d2 = d * d;
        m2 += d2;
        m4 += d2 * d2;
      }
      m2 /= len;
      m4 /= len;
      var rms = Math.sqrt(sumSq / len);
      var kurt = m2 > 0 ? m4 / (m2 * m2) : 0;
      var cf = rms > 0 ? maxAbs / rms : 0;
      return { rms: rms, k: kurt, cf: cf, peak: maxAbs };
    }

    // Build live right-edge cursor inside healthy scope
    var healthyLineEl = null;
    var healthyDotEl = null;
    if (cursorHealthyEl) {
      while (cursorHealthyEl.firstChild) cursorHealthyEl.removeChild(cursorHealthyEl.firstChild);
      healthyLineEl = el('line', {
        x1: '1204',
        y1: String(Y0_HEALTHY - SCOPE_HALF_H),
        x2: '1204',
        y2: String(Y0_HEALTHY + SCOPE_HALF_H),
        stroke: 'var(--sk-blue-mid)',
        'stroke-width': '2',
        opacity: '0.35',
      }, cursorHealthyEl);
      healthyDotEl = el('circle', {
        cx: '1204',
        cy: String(Y0_HEALTHY),
        r: '5.5',
        fill: 'var(--sk-blue-mid)',
        stroke: 'var(--sk-card)',
        'stroke-width': '2',
        opacity: hasSignals ? '1' : '0',
      }, cursorHealthyEl);
    }

    var envelopeRows = hasSignals ? [
      [traceHealthyEl, Signals.healthy, Y0_HEALTHY],
      [traceEarlyEl, Signals.early, Y0_EARLY],
      [traceClippedEl, Signals.clipped, Y0_CLIPPED],
    ].filter(row => row[0]).map(([node, data, zero]) => ({
      node: node, parts: buildScrollingEnvelope(data, zero), block: -1,
    })) : [];

    // Populate long envelope traces and aligned burst marks once in setup
    var features = null;
    var insetStrongVals = null;
    var insetClippedVals = null;
    var insetStrongPathStrs = null;
    var insetClippedPathStrs = null;

    if (hasSignals) {

      buildMarks(marksEarlyEl, Y0_EARLY);
      buildMarks(marksClippedEl, Y0_CLIPPED);

      features = computeFeatures(Signals.strong);

      // Find the burst with maximum peak amplitude in Signals.strong
      var bestBurst = FIRST_BURST_SAMPLE;
      var bestPeak = -1;
      var sLen = Signals.strong.length;
      for (var b = FIRST_BURST_SAMPLE; b < sLen; b += SAMPLES_PER_BALL_PASS) {
        var bMax = 0;
        for (var k = 0; k < SAMPLES_PER_BALL_PASS; k++) {
          var av = Math.abs(Signals.strong[(b + k) % sLen]);
          if (av > bMax) bMax = av;
        }
        if (bMax > bestPeak) {
          bestPeak = bMax;
          bestBurst = b;
        }
      }

      var winStart = bestBurst - WIN_PRE;
      insetStrongVals = new Array(WIN_LEN);
      insetClippedVals = new Array(WIN_LEN);
      insetStrongPathStrs = new Array(WIN_LEN);
      insetClippedPathStrs = new Array(WIN_LEN);

      var accStrong = '';
      var accClipped = '';
      var cLen = Signals.clipped.length;
      for (var i = 0; i < WIN_LEN; i++) {
        var idxS = ((winStart + i) % sLen + sLen) % sLen;
        var idxC = ((winStart + i) % cLen + cLen) % cLen;
        var vs = Signals.strong[idxS];
        var vc = Signals.clipped[idxC];
        insetStrongVals[i] = vs;
        insetClippedVals[i] = vc;
        var xi = xInset(i).toFixed(1);
        var ys = yInset(vs).toFixed(1);
        var yc = yInset(vc).toFixed(1);
        var cmd = i === 0 ? 'M' : 'L';
        accStrong += cmd + xi + ' ' + ys;
        accClipped += cmd + xi + ' ' + yc;
        insetStrongPathStrs[i] = accStrong;
        insetClippedPathStrs[i] = accClipped;
      }
    }

    // Bind or create inset elements (works seamlessly whether SVG includes full inset or stops at zoom-cone)
    var insetPanelTargets = [];
    var insetClipG = null;
    var insetStrongPathEl = null;
    var insetClippedPathEl = null;
    var insetCursorLineEl = null;
    var insetDotStrongEl = null;
    var insetDotClippedEl = null;
    var rmsValEl = null;
    var kValEl = null;
    var cfValEl = null;
    var builtFallbackInset = false;

    if (insetWrapEl) {
      var childNodes = insetWrapEl.children || insetWrapEl.childNodes;
      for (var cn = 0; cn < childNodes.length; cn++) {
        var child = childNodes[cn];
        if (child.nodeType !== 1) continue;
        if (child === insetBracketEl || child === zoomConeEl) continue;
        insetPanelTargets.push(child);
      }

      // Check for existing clip-inset group inside insetWrap
      var gList = insetWrapEl.querySelectorAll('g');
      for (var gi = 0; gi < gList.length; gi++) {
        var cp = gList[gi].getAttribute('clip-path') || '';
        if (cp.indexOf('motor-waveform-reveal-clip-inset') !== -1) {
          insetClipG = gList[gi];
          break;
        }
      }

      if (insetClipG) {
        var paths = insetClipG.querySelectorAll('path');
        for (var pi = 0; pi < paths.length; pi++) {
          var pid = paths[pi].getAttribute('id') || '';
          if (!insetStrongPathEl && /strong|true|full|raw|uncap/i.test(pid)) {
            insetStrongPathEl = paths[pi];
          } else if (!insetClippedPathEl && /clip|cap|cut|rail/i.test(pid)) {
            insetClippedPathEl = paths[pi];
          }
        }
        if (!insetStrongPathEl && paths.length >= 1) {
          insetStrongPathEl = paths[0] !== insetClippedPathEl ? paths[0] : null;
        }
        if (!insetClippedPathEl && paths.length >= 2) {
          insetClippedPathEl = paths[1] !== insetStrongPathEl ? paths[1] : null;
        }
        if (!insetStrongPathEl) {
          insetStrongPathEl = el('path', {
            fill: 'none',
            stroke: 'var(--sk-accent)',
            'stroke-width': '2.8',
            'stroke-linejoin': 'round',
            'stroke-linecap': 'round',
          }, insetClipG);
          if (insetClippedPathEl && insetClippedPathEl.parentNode === insetClipG) {
            insetClipG.insertBefore(insetStrongPathEl, insetClippedPathEl);
          }
        }
        if (!insetClippedPathEl) {
          insetClippedPathEl = el('path', {
            fill: 'none',
            stroke: 'var(--sk-navy)',
            'stroke-width': '2.8',
            'stroke-linejoin': 'round',
            'stroke-linecap': 'round',
          }, insetClipG);
        }

        // Locate feature value <text> elements inside insetWrap if present
        var texts = insetWrapEl.querySelectorAll('text');
        var tickSet = { '40': 1, '+40': 1, '−40': 1, '-40': 1, '0': 1, '6': 1, '+6': 1, '−6': 1, '-6': 1 };
        for (var ti = 0; ti < texts.length; ti++) {
          var tEl = texts[ti];
          var tid = tEl.getAttribute('id') || '';
          var raw = (tEl.textContent || '').trim();
          if (tickSet[raw]) continue;
          if (/label|title|unit/i.test(tid)) continue;
          if (!rmsValEl && (/rms/i.test(tid) || /^4\.\d+/.test(raw))) {
            if (!/^rms$/i.test(raw)) rmsValEl = tEl;
          } else if (!kValEl && (/(kurt|(^|[-_])k([-_]|$))/i.test(tid) || /^30(\.\d)?$/.test(raw))) {
            if (!/^(k|kurtosis)$/i.test(raw)) kValEl = tEl;
          } else if (!cfValEl && (/(crest|(^|[-_])cf([-_]|$))/i.test(tid) || /^9(\.\d)?$/.test(raw))) {
            if (!/^(cf|crest|crest factor)$/i.test(raw)) cfValEl = tEl;
          }
        }
      } else {
        // Fallback: construct the matching ±40 inset panel inside insetWrap (exact coordinates from clip-inset & rail-leader-inset)
        builtFallbackInset = true;
        var panelG = el('g', { 'data-generated': 'inset-panel' }, insetWrapEl);
        insetPanelTargets.push(panelG);

        // Card frame aligned with zoom-cone right edge (1236, 352..622) and scopes right edge (1208)
        el('rect', {
          x: '1236',
          y: '352',
          width: '564',
          height: '270',
          rx: '14',
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': '3.5',
          'stroke-linejoin': 'round',
        }, panelG);

        // Inset plot background & ±6 rail bands
        el('rect', {
          x: String(INSET_X0),
          y: String(INSET_Y0 - INSET_HALF_H),
          width: String(INSET_W),
          height: String(INSET_HALF_H * 2),
          fill: 'var(--sk-card)',
        }, panelG);

        var yRailPlus = yInset(6).toFixed(1);  // 470.0
        var yRailMinus = yInset(-6).toFixed(1); // 506.0
        el('rect', {
          x: String(INSET_X0),
          y: String(INSET_Y0 - INSET_HALF_H),
          width: String(INSET_W),
          height: String(Number(yRailPlus) - (INSET_Y0 - INSET_HALF_H)),
          fill: 'var(--sk-accent-soft)',
          opacity: '0.4',
        }, panelG);
        el('rect', {
          x: String(INSET_X0),
          y: yRailMinus,
          width: String(INSET_W),
          height: String((INSET_Y0 + INSET_HALF_H) - Number(yRailMinus)),
          fill: 'var(--sk-accent-soft)',
          opacity: '0.4',
        }, panelG);

        // Zero line & solid ±6 rails
        el('line', {
          x1: String(INSET_X0),
          y1: String(INSET_Y0),
          x2: String(INSET_X0 + INSET_W),
          y2: String(INSET_Y0),
          stroke: 'var(--sk-pale-border)',
          'stroke-width': '2',
        }, panelG);
        el('line', {
          x1: String(INSET_X0),
          y1: yRailPlus,
          x2: String(INSET_X0 + INSET_W),
          y2: yRailPlus,
          stroke: 'var(--sk-accent)',
          'stroke-width': '2.5',
        }, panelG);
        el('line', {
          x1: String(INSET_X0),
          y1: yRailMinus,
          x2: String(INSET_X0 + INSET_W),
          y2: yRailMinus,
          stroke: 'var(--sk-accent)',
          'stroke-width': '2.5',
        }, panelG);

        // Ticks & 40 px labels (≥20 px spacing)
        var ticksG = el('g', {
          stroke: 'var(--sk-navy)',
          'stroke-width': '3',
          'stroke-linecap': 'round',
        }, panelG);
        el('line', { x1: '1340', y1: '368', x2: '1350', y2: '368' }, ticksG);
        el('line', { x1: '1340', y1: '488', x2: '1350', y2: '488' }, ticksG);
        el('line', { x1: '1340', y1: '608', x2: '1350', y2: '608' }, ticksG);

        var t40 = el('text', {
          x: '1332', y: '400', 'text-anchor': 'end',
          'font-family': 'inherit', 'font-size': '40', 'font-weight': '650', fill: 'var(--sk-navy)',
        }, panelG);
        t40.textContent = '40';

        var t0 = el('text', {
          x: '1332', y: '502', 'text-anchor': 'end',
          'font-family': 'inherit', 'font-size': '40', 'font-weight': '650', fill: 'var(--sk-navy)',
        }, panelG);
        t0.textContent = '0';

        var tm40 = el('text', {
          x: '1332', y: '606', 'text-anchor': 'end',
          'font-family': 'inherit', 'font-size': '40', 'font-weight': '650', fill: 'var(--sk-navy)',
        }, panelG);
        tm40.textContent = '−40';

        // Clipped trace container
        insetClipG = el('g', { 'clip-path': 'url(#motor-waveform-reveal-clip-inset)' }, panelG);
        insetStrongPathEl = el('path', {
          fill: 'none',
          stroke: 'var(--sk-accent)',
          'stroke-width': '2.8',
          'stroke-linejoin': 'round',
          'stroke-linecap': 'round',
        }, insetClipG);
        insetClippedPathEl = el('path', {
          fill: 'none',
          stroke: 'var(--sk-navy)',
          'stroke-width': '2.8',
          'stroke-linejoin': 'round',
          'stroke-linecap': 'round',
        }, insetClipG);

        // Inset border on top
        el('rect', {
          x: String(INSET_X0),
          y: String(INSET_Y0 - INSET_HALF_H),
          width: String(INSET_W),
          height: String(INSET_HALF_H * 2),
          fill: 'none',
          stroke: 'var(--sk-navy)',
          'stroke-width': '3',
          'stroke-linejoin': 'round',
        }, panelG);

        // Continue rail-leader-inset cleanly over card bottom to exact -6 rail dot at (1445, 506)
        el('line', {
          x1: '1445',
          y1: '622',
          x2: '1445',
          y2: yRailMinus,
          stroke: 'var(--sk-accent)',
          'stroke-width': '3',
          'stroke-linecap': 'round',
        }, panelG);
        el('circle', {
          cx: '1445',
          cy: yRailMinus,
          r: '5',
          fill: 'var(--sk-accent)',
        }, panelG);

        // Feature readout rows (40 px labels, 56 px numbers, starting as "–")
        var rows = [
          { lbl: 'RMS', y: '424', key: 'rms' },
          { lbl: 'K', y: '504', key: 'k' },
          { lbl: 'CF', y: '584', key: 'cf' },
        ];
        for (var r = 0; r < rows.length; r++) {
          var lblEl = el('text', {
            x: '1560', y: rows[r].y, 'text-anchor': 'start',
            'font-family': 'inherit', 'font-size': '40', 'font-weight': '650', fill: 'var(--sk-navy)',
          }, panelG);
          lblEl.textContent = rows[r].lbl;

          var valEl = el('text', {
            x: '1782', y: rows[r].y, 'text-anchor': 'end',
            'font-family': 'inherit', 'font-size': '56', 'font-weight': '650', fill: 'var(--sk-navy)',
          }, panelG);
          valEl.textContent = '–';
          if (rows[r].key === 'rms') rmsValEl = valEl;
          if (rows[r].key === 'k') kValEl = valEl;
          if (rows[r].key === 'cf') cfValEl = valEl;
        }
      }

      // Live phase cursor inside insetClipG
      if (insetClipG) {
        insetCursorLineEl = el('line', {
          x1: String(INSET_X0),
          y1: String(INSET_Y0 - INSET_HALF_H),
          x2: String(INSET_X0),
          y2: String(INSET_Y0 + INSET_HALF_H),
          stroke: 'var(--sk-accent)',
          'stroke-width': '1.8',
          opacity: '0',
        }, insetClipG);
        insetDotStrongEl = el('circle', {
          cx: String(INSET_X0),
          cy: String(INSET_Y0),
          r: '5',
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-card)',
          'stroke-width': '1.8',
          opacity: '0',
        }, insetClipG);
        insetDotClippedEl = el('circle', {
          cx: String(INSET_X0),
          cy: String(INSET_Y0),
          r: '4.5',
          fill: 'var(--sk-navy)',
          stroke: 'var(--sk-card)',
          'stroke-width': '1.6',
          opacity: '0',
        }, insetClipG);
      }
    }

    // Visual target presets per step (1..4)
    var TARGETS = {
      1: {
        notch: 0,
        scopeHealthy: 1,
        scopeEarly: 0,
        scopeClipped: 0,
        traceEarly: 0,
        traceClipped: 0,
        rails: 0,
        railLabel: 0,
        inset: 0,
        insetScale: 0,
      },
      2: {
        notch: 1,
        scopeHealthy: 0.85,
        scopeEarly: 1,
        scopeClipped: 1,
        traceEarly: 1,
        traceClipped: 1,
        rails: 1,
        railLabel: 1,
        inset: 0,
        insetScale: 0,
      },
      3: {
        notch: 1,
        scopeHealthy: 0.78,
        scopeEarly: 0.82,
        scopeClipped: 1,
        traceEarly: 1,
        traceClipped: 1,
        rails: 1,
        railLabel: 1,
        inset: 1,
        insetScale: 1,
      },
      4: {
        notch: 1,
        scopeHealthy: 0.9,
        scopeEarly: 1,
        scopeClipped: 1,
        traceEarly: 1,
        traceClipped: 1,
        rails: 1,
        railLabel: 1,
        inset: 1,
        insetScale: 1,
      },
    };

    // Cached attribute helpers to keep per-frame mutations minimal
    var cache = {};
    function setOp(node, key, val) {
      if (!node) return;
      var qv = Math.round(clamp(val, 0, 1) * 1000) / 1000;
      if (cache[key] === qv) return;
      cache[key] = qv;
      node.setAttribute('opacity', String(qv));
    }

    function setTf(node, key, str) {
      if (!node) return;
      if (cache[key] === str) return;
      cache[key] = str;
      if (str) node.setAttribute('transform', str);
      else node.removeAttribute('transform');
    }

    function setFeaturesText(showValues) {
      var flag = showValues && features ? 1 : 0;
      if (cache.featShown === flag) return;
      cache.featShown = flag;
      if (rmsValEl) rmsValEl.textContent = flag ? features.rms.toFixed(2) : '–';
      if (kValEl) kValEl.textContent = flag ? features.k.toFixed(1) : '–';
      if (cfValEl) cfValEl.textContent = flag ? features.cf.toFixed(1) : '–';
    }

    this._state = {
      BEARING_CX: BEARING_CX,
      BEARING_CY: BEARING_CY,
      SCOPE_X0: SCOPE_X0,
      SCOPE_W: SCOPE_W,
      SCOPE_HALF_H: SCOPE_HALF_H,
      Y0_HEALTHY: Y0_HEALTHY,
      Y0_EARLY: Y0_EARLY,
      Y0_CLIPPED: Y0_CLIPPED,
      INSET_X0: INSET_X0,
      INSET_W: INSET_W,
      INSET_Y0: INSET_Y0,
      INSET_HALF_H: INSET_HALF_H,
      WIN_LEN: WIN_LEN,
      WIN_PRE: WIN_PRE,
      SHAFT_DEG_PER_SEC: SHAFT_DEG_PER_SEC,
      CAGE_DEG_PER_SEC: CAGE_DEG_PER_SEC,
      BALL_STEP_DEG: BALL_STEP_DEG,
      SAMPLES_PER_SEC: SAMPLES_PER_SEC,
      FIRST_BURST_SAMPLE: FIRST_BURST_SAMPLE,
      FEED_DURATION: FEED_DURATION,
      STEP_FADE: STEP_FADE,
      N: N,
      hasSignals: hasSignals,
      cableLen: cableLen,
      envelopeRows: envelopeRows,
      features: features,
      insetStrongVals: insetStrongVals,
      insetClippedVals: insetClippedVals,
      insetStrongPathStrs: insetStrongPathStrs,
      insetClippedPathStrs: insetClippedPathStrs,
      builtFallbackInset: builtFallbackInset,
      xInset: xInset,
      yInset: yInset,
      yScope: yScope,
      clamp: clamp,
      easeOutCubic: easeOutCubic,
      TARGETS: TARGETS,
      setOp: setOp,
      setTf: setTf,
      setFeaturesText: setFeaturesText,
      cache: cache,

      // DOM refs
      shaftEl: shaftEl,
      cageEl: cageEl,
      notchEl: notchEl,
      notchFlashEl: notchFlashEl,
      sensorCableEl: sensorCableEl,
      signalPulseEl: signalPulseEl,
      timeAxisEl: timeAxisEl,
      scopeHealthyEl: scopeHealthyEl,
      scopeEarlyEl: scopeEarlyEl,
      scopeClippedEl: scopeClippedEl,
      traceHealthyEl: traceHealthyEl,
      traceEarlyEl: traceEarlyEl,
      traceClippedEl: traceClippedEl,
      marksEarlyEl: marksEarlyEl,
      marksClippedEl: marksClippedEl,
      healthyLineEl: healthyLineEl,
      healthyDotEl: healthyDotEl,
      railsBandEl: railsBandEl,
      railsScope3El: railsScope3El,
      railLeaderScopeEl: railLeaderScopeEl,
      railLeaderInsetEl: railLeaderInsetEl,
      railLabelEl: railLabelEl,
      insetWrapEl: insetWrapEl,
      insetBracketEl: insetBracketEl,
      zoomConeEl: zoomConeEl,
      insetPanelTargets: insetPanelTargets,
      insetStrongPathEl: insetStrongPathEl,
      insetClippedPathEl: insetClippedPathEl,
      insetCursorLineEl: insetCursorLineEl,
      insetDotStrongEl: insetDotStrongEl,
      insetDotClippedEl: insetDotClippedEl,
      rmsValEl: rmsValEl,
      kValEl: kValEl,
      cfValEl: cfValEl,

      // Step tracking
      curStep: 1,
      prevStep: 1,
      hasStepped: false,
      lastFeedCount: -1,
    };

    // Start in clean step 1 state immediately so data are visible at t = 0
    setFeaturesText(false);
    this.draw(api, 0, 0);
  },

  step(n, api) {
    var st = this._state;
    if (!st) return;
    var next = n < 1 ? 1 : n > 4 ? 4 : n;
    // The two labels stand beside the records first and beside the magnifier once it is there
    var unit = document.getElementById('motor-waveform-reveal-unit'), sim = document.getElementById('motor-waveform-reveal-sim-label');
    if (unit) { unit.setAttribute('x', next < 3 ? 572 : 1304); unit.setAttribute('y', next < 3 ? 334 : 314); }
    if (sim) { sim.setAttribute('x', next < 3 ? 1240 : 1788); sim.setAttribute('y', next < 3 ? 446 : 668); sim.setAttribute('text-anchor', next < 3 ? 'start' : 'end'); }
    if (!st.hasStepped) {
      // Allow jumping directly to any step without flashing from step 1
      st.prevStep = next;
      st.curStep = next;
      st.hasStepped = true;
    } else if (next !== st.curStep) {
      st.prevStep = st.curStep;
      st.curStep = next;
    }
    if (st.curStep === 3) {
      st.lastFeedCount = -1;
    }
  },

  draw(api, t, dt) {
    var st = this._state;
    if (!st) return;

    var safeT = typeof t === 'number' && t > 0 ? t : 0;
    var stepStarted = api && typeof api.stepStarted === 'number' ? api.stepStarted : 0;
    var stepAge = Math.max(0, safeT - stepStarted);
    var blend = st.prevStep === st.curStep ? 1 : st.easeOutCubic(stepAge / st.STEP_FADE);

    var a = st.TARGETS[st.prevStep] || st.TARGETS[1];
    var b = st.TARGETS[st.curStep] || st.TARGETS[1];
    function lerp(k) {
      return a[k] + (b[k] - a[k]) * blend;
    }

    // Bearing kinematics (pure functions of t — smooth across pause, seek, step changes)
    var shaftDeg = (st.SHAFT_DEG_PER_SEC * safeT) % 360;
    var cageDeg = (st.CAGE_DEG_PER_SEC * safeT) % 360;
    var ballPassPhase = (((st.CAGE_DEG_PER_SEC * safeT) % st.BALL_STEP_DEG) + st.BALL_STEP_DEG) % st.BALL_STEP_DEG / st.BALL_STEP_DEG;

    st.setTf(st.shaftEl, 'tfShaft', 'rotate(' + shaftDeg.toFixed(2) + ' ' + st.BEARING_CX + ' ' + st.BEARING_CY + ')');
    st.setTf(st.cageEl, 'tfCage', 'rotate(' + cageDeg.toFixed(2) + ' ' + st.BEARING_CX + ' ' + st.BEARING_CY + ')');

    // Synchronized continuous sample index (ball-0 at 6 o'clock == sample 50; +200 per ball pass)
    var contSample = st.FIRST_BURST_SAMPLE + st.SAMPLES_PER_SEC * safeT;
    var wrapSample = ((contSample % st.N) + st.N) % st.N;
    var tx = -((wrapSample / st.N) * st.SCOPE_W);
    var scrollTf = 'translate(' + tx.toFixed(2) + ' 0)';

    var firstColumn = Math.floor(-tx / 300) * 150;
    var visibleColumns = Math.ceil((st.SCOPE_W + 300) / 2) + 2;
    for (var row of st.envelopeRows) {
      if (row.block !== firstColumn) {
        row.block = firstColumn;
        var path = row.parts.slice(firstColumn, firstColumn + visibleColumns).join('');
        row.node.setAttribute('d', path.replace(/^L/, 'M'));
      }
      row.node.setAttribute('transform', scrollTf);
    }
    st.setTf(st.marksEarlyEl, 'tfMarksE', scrollTf);
    st.setTf(st.marksClippedEl, 'tfMarksC', scrollTf);

    // Live dot on healthy scope right edge (x = 1204)
    if (st.hasSignals && st.healthyDotEl) {
      var dotOffsetSamples = ((1208 - 1204) / st.SCOPE_W) * st.N;
      var sDot = ((Math.round(contSample - dotOffsetSamples) % st.N) + st.N) % st.N;
      var vDot = Signals.healthy[sDot];
      var cyDot = st.yScope(vDot, st.Y0_HEALTHY).toFixed(1);
      if (st.cache.hDotY !== cyDot) {
        st.cache.hDotY = cyDot;
        st.healthyDotEl.setAttribute('cy', cyDot);
      }
      var dotR = (5.0 + 0.8 * Math.sin(safeT * 5.0)).toFixed(2);
      if (st.cache.hDotR !== dotR) {
        st.cache.hDotR = dotR;
        st.healthyDotEl.setAttribute('r', dotR);
      }
    }

    // Step-driven opacities
    var notchOp = lerp('notch');
    st.setOp(st.notchEl, 'opNotch', notchOp);
    st.setTf(st.timeAxisEl, 'tfTimeAxis', st.curStep === 1 ? 'translate(0 -184)' : '');
    st.setOp(st.scopeHealthyEl, 'opScopeH', lerp('scopeHealthy'));
    st.setOp(st.scopeEarlyEl, 'opScopeE', lerp('scopeEarly'));
    st.setOp(st.scopeClippedEl, 'opScopeC', lerp('scopeClipped'));

    var tEarlyOp = lerp('traceEarly');
    var tClipOp = lerp('traceClipped');
    st.setOp(st.traceEarlyEl, 'opTraceE', tEarlyOp);
    st.setOp(st.marksEarlyEl, 'opMarksE', tEarlyOp);
    st.setOp(st.traceClippedEl, 'opTraceC', tClipOp);
    st.setOp(st.marksClippedEl, 'opMarksC', tClipOp);

    var railsOp = lerp('rails');
    st.setOp(st.railsBandEl, 'opRailsBand', railsOp);
    st.setOp(st.railsScope3El, 'opRailsScope3', railsOp);

    var railLblOp = lerp('railLabel');
    st.setOp(st.railLeaderScopeEl, 'opRailLeadS', railLblOp);
    st.setOp(st.railLabelEl, 'opRailLbl', railLblOp);

    var insetOp = lerp('inset');
    var insetScaleP = st.easeOutCubic(lerp('insetScale'));
    st.setOp(st.insetWrapEl, 'opInset', insetOp);
    st.setOp(st.railLeaderInsetEl, 'opRailLeadI', insetOp);

    // Grow inset panel smoothly out of clipped scope right edge (1236, 580)
    var panelTf = '';
    if (insetScaleP < 0.999) {
      var sx = (0.08 + 0.92 * insetScaleP).toFixed(3);
      var sy = sx;
      panelTf = 'translate(1236 580) scale(' + sx + ' ' + sy + ') translate(-1236 -580)';
    }
    for (var pi = 0; pi < st.insetPanelTargets.length; pi++) {
      st.setTf(st.insetPanelTargets[pi], 'tfInsetP' + pi, panelTf);
    }

    // Subtle bracket pulse synced to ball pass in steps 2–4
    if (st.insetBracketEl) {
      var bPulse = notchOp * (0.68 + 0.32 * Math.exp(-ballPassPhase * 4.0));
      st.setOp(st.insetBracketEl, 'opBracket', bPulse);
    }

    // Notch impact flash + sensor cable pulse synced to exact ball pass (steps 2–4)
    if (notchOp > 0.01) {
      var flashRaw = ballPassPhase < 0.025
        ? ballPassPhase / 0.025
        : Math.exp(-(ballPassPhase - 0.025) * 6.5);
      st.setOp(st.notchFlashEl, 'opFlash', notchOp * flashRaw);
      var fScale = (1 + ballPassPhase * 0.28).toFixed(3);
      st.setTf(st.notchFlashEl, 'tfFlash', 'translate(252 624) scale(' + fScale + ') translate(-252 -624)');

      if (st.cableLen > 0 && st.signalPulseEl) {
        var pulseDur = 0.65;
        if (ballPassPhase < pulseDur) {
          var u = ballPassPhase / pulseDur;
          var pt = st.sensorCableEl.getPointAtLength(u * st.cableLen);
          var pxs = pt.x.toFixed(1);
          var pys = pt.y.toFixed(1);
          if (st.cache.pX !== pxs) {
            st.cache.pX = pxs;
            st.signalPulseEl.setAttribute('cx', pxs);
          }
          if (st.cache.pY !== pys) {
            st.cache.pY = pys;
            st.signalPulseEl.setAttribute('cy', pys);
          }
          var pFade = u < 0.1 ? u / 0.1 : u > 0.85 ? (1 - u) / 0.15 : 1;
          st.setOp(st.signalPulseEl, 'opPulse', notchOp * pFade);
        } else {
          st.setOp(st.signalPulseEl, 'opPulse', 0);
        }
      }
    } else {
      st.setOp(st.notchFlashEl, 'opFlash', 0);
      st.setOp(st.signalPulseEl, 'opPulse', 0);
    }

    // Inset waveform feed and feature reveal
    var showFeatures = false;
    var feedCount = st.WIN_LEN;
    if (st.curStep === 1) {
      feedCount = st.WIN_LEN;
      showFeatures = false;
    } else if (st.curStep === 2) {
      feedCount = st.WIN_LEN;
      showFeatures = false;
    } else if (st.curStep === 3) {
      var feedFrac = st.clamp(stepAge / st.FEED_DURATION, 0, 1);
      feedCount = Math.max(2, Math.round(st.WIN_LEN * feedFrac));
      showFeatures = feedFrac >= 1;
    } else {
      feedCount = st.WIN_LEN;
      showFeatures = true;
    }

    if (st.hasSignals && st.insetStrongPathEl && st.insetClippedPathEl) {
      if (st.lastFeedCount !== feedCount) {
        st.lastFeedCount = feedCount;
        var idx = feedCount - 1;
        st.insetStrongPathEl.setAttribute('d', st.insetStrongPathStrs[idx]);
        st.insetClippedPathEl.setAttribute('d', st.insetClippedPathStrs[idx]);
      }

      // Live synchronized phase cursor inside the inset window
      if (insetOp > 0.05 && st.insetCursorLineEl) {
        var iCursor;
        if (st.curStep === 3 && feedCount < st.WIN_LEN) {
          iCursor = feedCount - 1;
        } else {
          iCursor = (st.WIN_PRE + ballPassPhase * st.WIN_LEN) % st.WIN_LEN;
        }
        var i0 = Math.floor(iCursor);
        var i1 = (i0 + 1) % st.WIN_LEN;
        var frac = iCursor - i0;
        var cxInset = st.xInset(iCursor).toFixed(1);
        var vsCur = st.insetStrongVals[i0] + (st.insetStrongVals[i1] - st.insetStrongVals[i0]) * frac;
        var vcCur = st.insetClippedVals[i0] + (st.insetClippedVals[i1] - st.insetClippedVals[i0]) * frac;
        var ysCur = st.yInset(vsCur).toFixed(1);
        var ycCur = st.yInset(vcCur).toFixed(1);

        if (st.cache.iCurX !== cxInset) {
          st.cache.iCurX = cxInset;
          st.insetCursorLineEl.setAttribute('x1', cxInset);
          st.insetCursorLineEl.setAttribute('x2', cxInset);
          st.insetDotStrongEl.setAttribute('cx', cxInset);
          st.insetDotClippedEl.setAttribute('cx', cxInset);
        }
        if (st.cache.iCurYS !== ysCur) {
          st.cache.iCurYS = ysCur;
          st.insetDotStrongEl.setAttribute('cy', ysCur);
        }
        if (st.cache.iCurYC !== ycCur) {
          st.cache.iCurYC = ycCur;
          st.insetDotClippedEl.setAttribute('cy', ycCur);
        }
        st.setOp(st.insetCursorLineEl, 'opICurL', 0.4 * insetOp);
        st.setOp(st.insetDotStrongEl, 'opICurS', insetOp);
        st.setOp(st.insetDotClippedEl, 'opICurC', insetOp);
      } else {
        st.setOp(st.insetCursorLineEl, 'opICurL', 0);
        st.setOp(st.insetDotStrongEl, 'opICurS', 0);
        st.setOp(st.insetDotClippedEl, 'opICurC', 0);
      }
    }

    st.setFeaturesText(showFeatures);
  },

  dispose() {
    this._state = null;
  },
});

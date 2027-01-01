(() => {
  'use strict';

  const ID = 'pattern-definition';
  const SVG_NS = 'http://www.w3.org/2000/svg';

  // Bearing geometry & kinematics (exact from ART)
  const BEARING_X = 162;
  const HEALTHY_CY = 424;
  const EARLY_CY = 560;
  const SHAFT_DEG_PER_SEC = 180;          // clockwise, 1 rev per 2 s (30x slow-mo)
  const CAGE_RATIO = 0.42;
  const CAGE_DEG_PER_SEC = SHAFT_DEG_PER_SEC * CAGE_RATIO; // 75.6 deg/s
  const BALL_COUNT = 8;
  const BALL_STEP_DEG = 360 / BALL_COUNT; // 45 deg between balls
  const T_PASS = BALL_STEP_DEG / CAGE_DEG_PER_SEC; // 0.595238 s per notch pass

  // Trace recorder geometry (exact from ART clip rects & ±18 ticks)
  const REC_X_MIN = 330;
  const REC_X_MAX = 902;
  const REC_W = REC_X_MAX - REC_X_MIN;    // 572 px
  const TRACE_HALF_H = 48;                // 424-376 = 48 px
  const TRACE_AMP = 18;                   // ±18 m/s²
  const WINDOW_SAMPLES = 800;             // 4 bursts of 200 samples visible
  const BURST_PERIOD = 200;               // Signals.early bursts every 200 samples
  const PX_PER_SAMPLE = REC_W / WINDOW_SAMPLES; // 0.715 px/sample
  const COL_PX = 2;                       // min/max column width
  const BURST_HIGHLIGHT_PX = 116;         // ~162 samples ring-down width

  // Mixing desk scale geometry (exact from ART)
  const SCALE_Y0 = 756;                   // value = 0
  const SCALE_PX_PER_UNIT = 100;          // 100 px per ratio unit (0..3 -> 756..456)
  const SCALE_MAX = 3;

  // Routing bus polylines (exact from ART)
  const BUS_HEALTHY_PTS = [
    [906, 424],
    [932, 424],
    [932, 486],
    [954, 486],
  ];
  const BUS_EARLY_PTS = [
    [906, 560],
    [954, 560],
  ];

  // Channel definitions matching ART IDs & symmetry
  const CH_SPECS = [
    { key: 'rms', trackX: 1086, defX: 1132, defValY: 502, defNumY: 557, defDivY: 577, defDenY: 627, defDivW: 106 },
    { key: 'k',   trackX: 1320, defX: 1366, defValY: 502, defNumY: 557, defDivY: 577, defDenY: 627, defDivW: 106 },
    { key: 'cf',  trackX: 1554, defX: 1600, defValY: 502, defNumY: 557, defDivY: 577, defDenY: 627, defDivW: 106 },
  ];

  // Cycle durations (6–10 s each, finished state held >= 2.5 s)
  const STEP1_CYCLE = 8.0;
  const STEP3_CYCLE = 8.5;
  const STEP4_FRAME_FILL = 8 * T_PASS;    // 4.7619 s (2 full 800-sample windows)
  const STEP4_CYCLE = 14 * T_PASS;        // 8.3333 s (fill + recompute + 2.88 s hold)

  // Persistent state & cached DOM references
  let refs = null;
  let data = null;
  let state = {
    step: 0,
    stepStartedFallback: 0,
    lastT: 0,
  };
  let attrCache = new WeakMap();

  function setAttr(el, name, value) {
    if (!el) return;
    const str = String(value);
    let map = attrCache.get(el);
    if (!map) {
      map = Object.create(null);
      attrCache.set(el, map);
    }
    if (map[name] === str) return;
    map[name] = str;
    el.setAttribute(name, str);
  }

  function setText(el, text) {
    if (!el) return;
    const str = String(text);
    if (el.__txt === str) return;
    el.__txt = str;
    el.textContent = str;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      const keys = Object.keys(attrs);
      for (let i = 0; i < keys.length; i++) {
        node.setAttribute(keys[i], String(attrs[keys[i]]));
      }
    }
    return node;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
  }

  function clamp01(v) {
    return v < 0 ? 0 : (v > 1 ? 1 : v);
  }

  function lerp(a, b, u) {
    return a + (b - a) * u;
  }

  function easeOutCubic(u) {
    const x = 1 - clamp01(u);
    return 1 - x * x * x;
  }

  function easeInOutCubic(u) {
    const x = clamp01(u);
    return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
  }

  function easeOutBackSmall(u) {
    const x = clamp01(u);
    const c1 = 0.72; // gentle ~2.5% physical fader settle
    const c3 = c1 + 1;
    const xm = x - 1;
    return 1 + c3 * xm * xm * xm + c1 * xm * xm;
  }

  function isDataArray(a) {
    return Boolean(a && typeof a.length === 'number' && a.length > 0);
  }

  // Exact mapping functions: value -> y for traces and desk ratios
  function sampleToY(val, y0) {
    return y0 - (val / TRACE_AMP) * TRACE_HALF_H;
  }

  function ratioToY(r) {
    return SCALE_Y0 - clamp(r, 0, SCALE_MAX) * SCALE_PX_PER_UNIT;
  }

  function computeFeatures(arr) {
    const n = arr.length;
    if (!n) return { rms: 0, k: 0, cf: 0, peak: 0 };
    let sum = 0;
    let sumSq = 0;
    let peak = 0;
    for (let i = 0; i < n; i++) {
      const v = arr[i];
      sum += v;
      sumSq += v * v;
      const a = Math.abs(v);
      if (a > peak) peak = a;
    }
    const mean = sum / n;
    const rms = Math.sqrt(sumSq / n);
    let m2 = 0;
    let m4 = 0;
    for (let i = 0; i < n; i++) {
      const d = arr[i] - mean;
      const d2 = d * d;
      m2 += d2;
      m4 += d2 * d2;
    }
    m2 /= n;
    m4 /= n;
    const k = m2 > 0 ? m4 / (m2 * m2) : 0;
    const cf = rms > 0 ? peak / rms : 0;
    return { rms, k, cf, peak };
  }

  function detectBurstOnset(arr, period) {
    const n = arr.length;
    if (n < period * 4) return 50 % Math.max(1, n);
    const buckets = new Float64Array(period);
    const cycles = Math.min(30, Math.floor(n / period));
    for (let m = 0; m < cycles; m++) {
      const base = m * period;
      for (let k = 0; k < period; k++) {
        buckets[k] += Math.abs(arr[base + k]);
      }
    }
    let maxVal = 0;
    let maxIdx = 0;
    for (let k = 0; k < period; k++) {
      if (buckets[k] > maxVal) {
        maxVal = buckets[k];
        maxIdx = k;
      }
    }
    let onset = maxIdx;
    const thresh = maxVal * 0.35;
    for (let s = 0; s < 30; s++) {
      const prev = (onset - 1 + period) % period;
      if (buckets[prev] >= thresh) {
        onset = prev;
      } else {
        break;
      }
    }
    return onset;
  }

  // Min/max envelope per 2 px column across full record + WINDOW_SAMPLES wrap tail
  function buildTracePath(arr, y0) {
    const n = arr.length;
    const totalSamples = n + WINDOW_SAMPLES;
    const totalPx = totalSamples * PX_PER_SAMPLE;
    const cols = Math.floor(totalPx / COL_PX);
    const parts = new Array(cols * 2);
    let p = 0;

    for (let c = 0; c < cols; c++) {
      const x0 = c * COL_PX;
      const sStart = Math.floor(x0 / PX_PER_SAMPLE);
      let sEnd = Math.floor((x0 + COL_PX) / PX_PER_SAMPLE);
      if (sEnd <= sStart) sEnd = sStart + 1;

      let minV = Infinity;
      let maxV = -Infinity;
      let minIdx = sStart;
      let maxIdx = sStart;
      for (let s = sStart; s < sEnd; s++) {
        const v = arr[s % n];
        if (v < minV) { minV = v; minIdx = s; }
        if (v > maxV) { maxV = v; maxIdx = s; }
      }

      const yMin = sampleToY(minV, y0);
      const yMax = sampleToY(maxV, y0);
      const xStr = x0.toFixed(1);
      const xMid = (x0 + 1.0).toFixed(1);

      if (c === 0) {
        parts[p++] = 'M' + xStr + ' ' + yMin.toFixed(1);
        if (Math.abs(yMax - yMin) > 0.25) {
          parts[p++] = 'L' + xMid + ' ' + yMax.toFixed(1);
        }
      } else if (minIdx <= maxIdx) {
        parts[p++] = 'L' + xStr + ' ' + yMin.toFixed(1);
        if (Math.abs(yMax - yMin) > 0.25) {
          parts[p++] = 'L' + xMid + ' ' + yMax.toFixed(1);
        }
      } else {
        parts[p++] = 'L' + xStr + ' ' + yMax.toFixed(1);
        if (Math.abs(yMax - yMin) > 0.25) {
          parts[p++] = 'L' + xMid + ' ' + yMin.toFixed(1);
        }
      }
    }
    parts.length = p;
    return parts.join('');
  }

  function pointOnPolyline(pts, u) {
    let total = 0;
    for (let i = 1; i < pts.length; i++) {
      total += Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]);
    }
    const target = clamp01(u) * total;
    let acc = 0;
    for (let i = 1; i < pts.length; i++) {
      const dx = pts[i][0] - pts[i - 1][0];
      const dy = pts[i][1] - pts[i - 1][1];
      const seg = Math.hypot(dx, dy);
      if (acc + seg >= target || i === pts.length - 1) {
        const f = seg > 0 ? (target - acc) / seg : 0;
        return [pts[i - 1][0] + dx * f, pts[i - 1][1] + dy * f];
      }
      acc += seg;
    }
    return pts[0];
  }

  function quadBezier(x0, y0, cx, cy, x1, y1, u) {
    const t = clamp01(u);
    const inv = 1 - t;
    return [
      inv * inv * x0 + 2 * inv * t * cx + t * t * x1,
      inv * inv * y0 + 2 * inv * t * cy + t * t * y1,
    ];
  }

  function fmtFeature(key, val) {
    if (!isFinite(val)) return '–';
    if (key === 'rms') return val.toFixed(2);
    if (key === 'k') return Math.abs(val) >= 5 ? val.toFixed(1) : val.toFixed(2);
    return val.toFixed(1);
  }

  function fmtRatio(val) {
    if (!isFinite(val)) return '–';
    return val.toFixed(1);
  }

  function makeToken(parent, label, strokeVar, textVar) {
    const w = label.length >= 4 ? 108 : 84;
    const h = 48;
    const g = svgEl('g', { opacity: '0' });
    const rect = svgEl('rect', {
      x: (-w / 2).toFixed(1),
      y: (-h / 2).toFixed(1),
      width: w.toFixed(1),
      height: h.toFixed(1),
      rx: '8',
      fill: 'var(--sk-card)',
      stroke: strokeVar,
      'stroke-width': '2.8',
    });
    const text = svgEl('text', {
      x: '0',
      y: '14',
      'text-anchor': 'middle',
      'font-family': 'inherit',
      'font-size': '42',
      'font-weight': '650',
      fill: textVar,
    });
    text.textContent = label;
    g.appendChild(rect);
    g.appendChild(text);
    parent.appendChild(g);
    return { g, halfW: w / 2 };
  }

  function cleanupDynamic() {
    if (!refs) return;
    if (refs.fxLayer && refs.fxLayer.parentNode) refs.fxLayer.parentNode.removeChild(refs.fxLayer);
    if (refs.deskTicks) {
      while (refs.deskTicks.firstChild) refs.deskTicks.removeChild(refs.deskTicks.firstChild);
    }
    if (refs.healthyProgGroup && refs.healthyProgGroup.parentNode) refs.healthyProgGroup.parentNode.removeChild(refs.healthyProgGroup);
    if (refs.earlyProgGroup && refs.earlyProgGroup.parentNode) refs.earlyProgGroup.parentNode.removeChild(refs.earlyProgGroup);
    if (refs.knobKAccent && refs.knobKAccent.parentNode) refs.knobKAccent.parentNode.removeChild(refs.knobKAccent);
    if (refs.burstWrap && refs.earlyBurstParent && refs.earlyBurstTrace) {
      refs.earlyBurstParent.insertBefore(refs.earlyBurstTrace, refs.burstWrap);
      refs.burstWrap.parentNode.removeChild(refs.burstWrap);
    }
    if (refs.burstClip && refs.burstClip.parentNode) refs.burstClip.parentNode.removeChild(refs.burstClip);
    refs = null;
    data = null;
    attrCache = new WeakMap();
  }

  function updateChannelVisual(ch, ratio, styleMode, valText, valColor, valOp, numY, numOp, denY, denOp, divProg, divStrokeW, ledFill) {
    const clampedR = clamp(ratio, 0, SCALE_MAX);
    const yTop = ratioToY(clampedR);
    const barH = Math.max(0, SCALE_Y0 - yTop);

    setAttr(ch.bar, 'y', yTop.toFixed(1));
    setAttr(ch.bar, 'height', barH.toFixed(1));

    if (styleMode === 'accent') {
      setAttr(ch.bar, 'fill', 'var(--sk-accent-soft)');
      setAttr(ch.bar, 'stroke', 'var(--sk-accent)');
      setAttr(ch.bar, 'stroke-width', '3.8');
    } else if (styleMode === 'active') {
      setAttr(ch.bar, 'fill', 'var(--sk-pale-strong)');
      setAttr(ch.bar, 'stroke', ch.key === 'cf' ? 'var(--sk-blue-band)' : 'var(--sk-blue-mid)');
      setAttr(ch.bar, 'stroke-width', '3.3');
    } else {
      setAttr(ch.bar, 'fill', 'var(--sk-pale-strong)');
      setAttr(ch.bar, 'stroke', 'var(--sk-blue-line)');
      setAttr(ch.bar, 'stroke-width', '3');
    }

    setAttr(ch.knob, 'transform', 'translate(' + ch.trackX + ' ' + yTop.toFixed(1) + ')');

    setText(ch.val, valText);
    setAttr(ch.val, 'fill', valColor);
    setAttr(ch.val, 'opacity', valOp.toFixed(2));

    setAttr(ch.num, 'y', numY.toFixed(1));
    setAttr(ch.num, 'opacity', numOp.toFixed(2));

    setAttr(ch.den, 'y', denY.toFixed(1));
    setAttr(ch.den, 'opacity', denOp.toFixed(2));

    const divOp = divProg > 0.02 ? clamp01(divProg * 2.2) : 0;
    const x2Cur = ch.divX1 + (ch.divX2 - ch.divX1) * easeOutCubic(divProg);
    setAttr(ch.divline, 'x2', x2Cur.toFixed(1));
    setAttr(ch.divline, 'opacity', divOp.toFixed(2));
    setAttr(ch.divline, 'stroke-width', divStrokeW.toFixed(1));

    setAttr(ch.led, 'fill', ledFill);
  }

  Scene.register(ID, {
    setup(api) {
      cleanupDynamic();
      if (!api || !api.slide) return;
      const svg = api.slide.querySelector('#' + ID + '-svg');
      if (!svg) return;

      const q = (suffix) => svg.querySelector('#' + ID + '-' + suffix);

      const defs = svg.querySelector('defs');
      const deskTicks = q('desk-ticks');
      const healthyUnit = q('healthy-unit');
      const earlyUnit = q('early-unit');
      const earlyBurstTrace = q('early-burst-trace');

      // Minor tick marks on left side of each slider slot (0.25, 0.5, 0.75, ... up to 2.75)
      if (deskTicks) {
        for (let i = 0; i < CH_SPECS.length; i++) {
          const tx = CH_SPECS[i].trackX;
          for (let qStep = 1; qStep < 12; qStep++) {
            if (qStep % 4 === 0) continue; // skip 1, 2 (major grid lines)
            const val = qStep * 0.25;
            const y = ratioToY(val);
            const isHalf = qStep % 2 === 0;
            deskTicks.appendChild(svgEl('line', {
              x1: (tx - (isHalf ? 38 : 34)).toFixed(1),
              y1: y.toFixed(1),
              x2: (tx - 28).toFixed(1),
              y2: y.toFixed(1),
              stroke: 'var(--sk-pale-border)',
              'stroke-width': isHalf ? '2.2' : '1.6',
              'stroke-linecap': 'round',
            }));
          }
        }
      }

      // Dynamic clipPath in slide coordinates wrapping early-burst-trace
      let burstClip = null;
      let burstClipRect = null;
      let burstWrap = null;
      let earlyBurstParent = null;
      if (defs && earlyBurstTrace && earlyBurstTrace.parentNode) {
        burstClip = svgEl('clipPath', { id: ID + '-burst-clip' });
        burstClipRect = svgEl('rect', {
          id: ID + '-burst-clip-rect',
          x: '780',
          y: '508',
          width: '122',
          height: '104',
        });
        burstClip.appendChild(burstClipRect);
        defs.appendChild(burstClip);

        burstWrap = svgEl('g', {
          id: ID + '-burst-wrap',
          'clip-path': 'url(#' + ID + '-burst-clip)',
        });
        earlyBurstParent = earlyBurstTrace.parentNode;
        earlyBurstParent.insertBefore(burstWrap, earlyBurstTrace);
        burstWrap.appendChild(earlyBurstTrace);
      }

      // Frame accumulation progress hairlines at bottom edge of both recorders
      function makeProgBar(parent, y, fillVar) {
        if (!parent) return { group: null, bar: null };
        const g = svgEl('g', { opacity: '0' });
        g.appendChild(svgEl('rect', {
          x: String(REC_X_MIN + 2),
          y: String(y),
          width: String(REC_W - 4),
          height: '5',
          rx: '2.5',
          fill: 'var(--sk-pale-strong)',
        }));
        const bar = svgEl('rect', {
          x: String(REC_X_MIN + 2),
          y: String(y),
          width: '0',
          height: '5',
          rx: '2.5',
          fill: fillVar,
        });
        g.appendChild(bar);
        parent.appendChild(g);
        return { group: g, bar };
      }
      const healthyProg = makeProgBar(healthyUnit, 471, 'var(--sk-blue-mid)');
      const earlyProg = makeProgBar(earlyUnit, 607, 'var(--sk-accent)');

      // Read channel DOM refs & exact resting text coordinates from ART
      const channels = CH_SPECS.map((spec) => {
        const num = q('num-' + spec.key);
        const den = q('den-' + spec.key);
        const divline = q('divline-' + spec.key);
        const val = q('val-' + spec.key);
        const numX = num && num.getAttribute('x') !== null ? parseFloat(num.getAttribute('x')) : spec.defX;
        const numY = spec.defNumY;
        const denX = den && den.getAttribute('x') !== null ? parseFloat(den.getAttribute('x')) : spec.defX;
        const denY = spec.defDenY;
        const divX1 = divline && divline.getAttribute('x1') !== null ? parseFloat(divline.getAttribute('x1')) : spec.defX;
        const divX2 = spec.defX + spec.defDivW;
        return {
          key: spec.key,
          trackX: spec.trackX,
          bar: q('bar-' + spec.key),
          knob: q('knob-' + spec.key),
          led: q('led-' + spec.key),
          val,
          num,
          den,
          divline,
          numX,
          numY,
          denX,
          denY,
          divX1,
          divX2,
        };
      });

      // Orange cap overlay on K slider knob (matches pattern-definition-fader-cap geometry)
      let knobKAccent = null;
      const knobK = channels[1] && channels[1].knob;
      if (knobK) {
        knobKAccent = svgEl('g', { id: ID + '-knob-k-accent', opacity: '0' });
        knobKAccent.appendChild(svgEl('rect', {
          x: '-24', y: '-14', width: '48', height: '28', rx: '6',
          fill: 'var(--sk-accent)', stroke: 'var(--sk-navy)', 'stroke-width': '3.2', 'stroke-linejoin': 'round',
        }));
        knobKAccent.appendChild(svgEl('line', {
          x1: '-18', y1: '0', x2: '18', y2: '0',
          stroke: 'var(--sk-card)', 'stroke-width': '3.5', 'stroke-linecap': 'round',
        }));
        knobKAccent.appendChild(svgEl('line', {
          x1: '-14', y1: '7', x2: '14', y2: '7',
          stroke: 'var(--sk-navy)', 'stroke-width': '2', 'stroke-linecap': 'round',
        }));
        knobK.appendChild(knobKAccent);
      }

      // Compute features & build precomputed trace paths strictly from global Signals
      const hasSignals = (
        typeof Signals !== 'undefined' &&
        Signals &&
        isDataArray(Signals.healthy) &&
        isDataArray(Signals.early)
      );

      if (hasSignals) {
        const hArr = Signals.healthy;
        const eArr = Signals.early;
        const nSamples = Math.min(hArr.length, eArr.length);
        const hFeat = computeFeatures(hArr);
        const eFeat = computeFeatures(eArr);
        const ratios = {
          rms: hFeat.rms > 0 ? eFeat.rms / hFeat.rms : 1,
          k:   hFeat.k > 0   ? eFeat.k / hFeat.k     : 1,
          cf:  hFeat.cf > 0  ? eFeat.cf / hFeat.cf   : 1,
        };
        const burstOnset = detectBurstOnset(eArr, BURST_PERIOD);

        data = {
          nSamples,
          burstOnset,
          baseSample: burstOnset + WINDOW_SAMPLES, // ball #2 sits at 6 o'clock notch at t = 0
          healthy: hFeat,
          early: eFeat,
          ratios,
          strHealthy: {
            rms: fmtFeature('rms', hFeat.rms),
            k:   fmtFeature('k', hFeat.k),
            cf:  fmtFeature('cf', hFeat.cf),
          },
          strEarly: {
            rms: fmtFeature('rms', eFeat.rms),
            k:   fmtFeature('k', eFeat.k),
            cf:  fmtFeature('cf', eFeat.cf),
          },
          strRatio: {
            rms: fmtRatio(ratios.rms),
            k:   fmtRatio(ratios.k),
            cf:  fmtRatio(ratios.cf),
          },
        };

        const hPath = buildTracePath(hArr, HEALTHY_CY);
        const ePath = buildTracePath(eArr, EARLY_CY);
        setAttr(q('healthy-trace'), 'd', hPath);
        setAttr(q('early-trace'), 'd', ePath);
        setAttr(earlyBurstTrace, 'd', ePath);

        // Pre-fill channel paired number texts once in setup
        for (let i = 0; i < channels.length; i++) {
          const ch = channels[i];
          setText(ch.num, data.strEarly[ch.key]);
          setText(ch.den, data.strHealthy[ch.key]);
        }
      } else {
        data = null;
      }

      // Overlay layer for travelling bus dots and flying feature pills
      const fxLayer = svgEl('g', { id: ID + '-fx' });
      const busDotHealthy = svgEl('circle', {
        cx: '906', cy: '424', r: '7',
        fill: 'var(--sk-blue-mid)', stroke: 'var(--sk-card)', 'stroke-width': '2.5', opacity: '0',
      });
      const busDotEarly = svgEl('circle', {
        cx: '906', cy: '560', r: '7',
        fill: 'var(--sk-accent)', stroke: 'var(--sk-card)', 'stroke-width': '2.5', opacity: '0',
      });
      fxLayer.appendChild(busDotHealthy);
      fxLayer.appendChild(busDotEarly);

      const tokensHealthy = [];
      const tokensEarly = [];
      if (data) {
        for (let i = 0; i < channels.length; i++) {
          const key = channels[i].key;
          tokensHealthy.push(makeToken(fxLayer, data.strHealthy[key], 'var(--sk-blue-line)', 'var(--sk-blue-band)'));
          tokensEarly.push(makeToken(fxLayer, data.strEarly[key], 'var(--sk-accent)', 'var(--sk-navy)'));
        }
      }
      svg.appendChild(fxLayer);

      refs = {
        svg,
        deskTicks,
        healthyCage: q('healthy-cage'),
        healthyShaft: q('healthy-shaft'),
        healthyTrace: q('healthy-trace'),
        healthyWindow: q('healthy-window'),
        earlyCage: q('early-cage'),
        earlyShaft: q('early-shaft'),
        earlyTrace: q('early-trace'),
        earlyBurstBg: q('early-burst-bg'),
        earlyBurstTrace,
        earlyWindow: q('early-window'),
        notchFlash: q('notch-flash'),
        burstClip,
        burstClipRect,
        burstWrap,
        earlyBurstParent,
        healthyProgGroup: healthyProg.group,
        healthyProgBar: healthyProg.bar,
        earlyProgGroup: earlyProg.group,
        earlyProgBar: earlyProg.bar,
        knobKAccent,
        channels,
        fxLayer,
        busDotHealthy,
        busDotEarly,
        tokensHealthy,
        tokensEarly,
      };
    },

    step(n, api) {
      state.step = Math.max(0, Math.min(4, Math.floor(Number(n) || 0)));
      state.stepStartedFallback = (api && typeof api.stepStarted === 'number' && isFinite(api.stepStarted))
        ? api.stepStarted
        : state.lastT;
    },

    draw(api, t, dt) {
      if (!refs) return;
      const time = (typeof t === 'number' && isFinite(t) && t >= 0) ? t : 0;
      state.lastT = time;

      const started = (api && typeof api.stepStarted === 'number' && isFinite(api.stepStarted))
        ? api.stepStarted
        : state.stepStartedFallback;
      const st = Math.max(0, time - started);
      const step = state.step;

      // 1. Continuous bearing kinematics (clockwise shaft 1 rev / 2 s, cage 0.42x)
      const shaftDeg = (time * SHAFT_DEG_PER_SEC) % 360;
      const cageTotalDeg = time * CAGE_DEG_PER_SEC;
      const cageDeg = cageTotalDeg % 360;
      const cagePhase = ((cageTotalDeg % BALL_STEP_DEG) + BALL_STEP_DEG) % BALL_STEP_DEG;
      const passDt = cagePhase / CAGE_DEG_PER_SEC; // 0 .. 0.59524 s since last notch pass
      const hitEnv = Math.exp(-passDt / 0.16);
      const burstFadeOut = cagePhase > 36 ? 1 - (cagePhase - 36) / 9 : 1;

      setAttr(refs.healthyShaft, 'transform', 'translate(' + BEARING_X + ' ' + HEALTHY_CY + ') rotate(' + shaftDeg.toFixed(2) + ')');
      setAttr(refs.healthyCage,  'transform', 'translate(' + BEARING_X + ' ' + HEALTHY_CY + ') rotate(' + cageDeg.toFixed(2) + ')');
      setAttr(refs.earlyShaft,   'transform', 'translate(' + BEARING_X + ' ' + EARLY_CY + ') rotate(' + shaftDeg.toFixed(2) + ')');
      setAttr(refs.earlyCage,    'transform', 'translate(' + BEARING_X + ' ' + EARLY_CY + ') rotate(' + cageDeg.toFixed(2) + ')');

      // 2. Synchronized scrolling waveform traces (healthy & early feed left together)
      if (data) {
        const n = data.nSamples;
        const rawSamples = data.baseSample + (cageTotalDeg / BALL_STEP_DEG) * BURST_PERIOD;
        const headSample = WINDOW_SAMPLES + (((rawSamples - WINDOW_SAMPLES) % n + n) % n);
        const traceDx = REC_X_MAX - headSample * PX_PER_SAMPLE;
        const dxTransform = 'translate(' + traceDx.toFixed(2) + ' 0)';
        setAttr(refs.healthyTrace, 'transform', dxTransform);
        setAttr(refs.earlyTrace, 'transform', dxTransform);
        setAttr(refs.earlyBurstTrace, 'transform', dxTransform);
      }

      // Defaults for transient visual cues
      let hWinOp = 0;
      let eWinOp = 0;
      let notchOp = 0;
      let burstBgOp = 0;
      let burstTraceOp = 0;
      let progOp = 0;
      let progFrac = 0;
      let busOpH = 0;
      let busUH = 0;
      let busOpE = 0;
      let busUE = 0;
      let kCapOp = 0;

      // Default per-channel targets (resting at Healthy = 1)
      const chState = [
        { ratio: 1, mode: 'base', valTxt: '–', valCol: 'var(--sk-navy)', valOp: 1, numOff: -6, numOp: 0, denOff: 4, denOp: 0, divP: 0, divW: 3, led: 'var(--sk-card)' },
        { ratio: 1, mode: 'base', valTxt: '–', valCol: 'var(--sk-navy)', valOp: 1, numOff: -6, numOp: 0, denOff: 4, denOp: 0, divP: 0, divW: 3, led: 'var(--sk-card)' },
        { ratio: 1, mode: 'base', valTxt: '–', valCol: 'var(--sk-navy)', valOp: 1, numOff: -6, numOp: 0, denOff: 4, denOp: 0, divP: 0, divW: 3, led: 'var(--sk-card)' },
      ];

      // Flying token state (6 pills hidden unless launched)
      const tokenH = [
        { x: 954, y: 486, op: 0 },
        { x: 954, y: 486, op: 0 },
        { x: 954, y: 486, op: 0 },
      ];
      const tokenE = [
        { x: 954, y: 560, op: 0 },
        { x: 954, y: 560, op: 0 },
        { x: 954, y: 560, op: 0 },
      ];

      const hasData = Boolean(data);

      if (step === 0) {
        // Gentle ambient stream before step 1 fires
        const u = (time * 0.45) % 1;
        busOpH = 0.65 * Math.sin(u * Math.PI);
        busUH = u;
        busOpE = 0.65 * Math.sin(u * Math.PI);
        busUE = u;
      } else if (step === 1) {
        // Step 1: Paired complete windows send matched healthy & early features (8.0 s cycle, 5.1 s hold)
        const cyc = st % STEP1_CYCLE;
        const winFlash = cyc < 0.75 ? Math.sin((cyc / 0.75) * Math.PI) : 0;
        hWinOp = winFlash * 0.9;
        eWinOp = winFlash * 0.95;

        // Bus carrier dots precede token launches
        if (cyc < 1.1) {
          const u = clamp01(cyc / 0.75);
          busOpH = cyc < 0.75 ? 1 : 1 - (cyc - 0.75) / 0.35;
          busUH = easeInOutCubic(u);
          busOpE = busOpH;
          busUE = busUH;
        } else {
          const u = ((time * 0.4) % 1);
          busOpH = 0.4 * Math.sin(u * Math.PI);
          busUH = u;
          busOpE = 0.4 * Math.sin(u * Math.PI);
          busUE = u;
        }

        const fadeTail = cyc > 7.35 ? 1 - easeInOutCubic((cyc - 7.35) / 0.65) : 1;

        for (let i = 0; i < 3; i++) {
          const ch = refs.channels[i];
          const s = chState[i];
          const tStart = 0.45 + i * 0.24;
          const tDur = 1.05;
          const tArr = tStart + tDur;

          if (hasData) {
            if (cyc >= tStart && cyc < tArr) {
              const p = easeInOutCubic((cyc - tStart) / tDur);
              const txH = ch.denX + refs.tokensHealthy[i].halfW - 10;
              const tyH = ch.denY + s.denOff - 14;
              const ptH = quadBezier(954, 486, (954 + txH) * 0.5, Math.min(640, (486 + tyH) * 0.5 + 32), txH, tyH, p);
              tokenH[i].x = ptH[0];
              tokenH[i].y = ptH[1];
              tokenH[i].op = Math.min(1, Math.min(p * 6, (1 - p) * 6 + 0.15));

              const txE = ch.numX + refs.tokensEarly[i].halfW - 10;
              const tyE = ch.numY + s.numOff - 14;
              const ptE = quadBezier(954, 560, (954 + txE) * 0.5, Math.min(560, tyE) - 44, txE, tyE, p);
              tokenE[i].x = ptE[0];
              tokenE[i].y = ptE[1];
              tokenE[i].op = tokenH[i].op;
            }
            if (cyc >= tArr - 0.08) {
              const arrOp = clamp01((cyc - (tArr - 0.08)) / 0.18) * fadeTail;
              s.numOp = arrOp;
              s.denOp = arrOp;
              s.led = arrOp > 0.5 ? 'var(--sk-blue-line)' : 'var(--sk-card)';
            }
          }
        }
      } else if (step === 2) {
        // Step 2: Notch pass spotlight — early waveform rings down in orange while healthy rolls smoothly
        notchOp = hitEnv;
        burstBgOp = (0.25 + 0.65 * hitEnv) * burstFadeOut;
        burstTraceOp = burstFadeOut;

        const u = (time * 0.45) % 1;
        busOpH = 0.55 * Math.sin(u * Math.PI);
        busUH = u;
        busOpE = clamp01(0.25 + 0.75 * hitEnv);
        busUE = clamp01(passDt / 0.45);

        for (let i = 0; i < 3; i++) {
          const s = chState[i];
          if (hasData) {
            s.numOp = 1;
            s.denOp = 1;
          }
          s.led = hitEnv > 0.45 ? 'var(--sk-accent-soft)' : 'var(--sk-card)';
        }
      } else if (step === 3) {
        // Step 3: Replay sweep -> paired values slide into divisions -> bars rise from 1 (8.5 s cycle, 3.6 s hold)
        const cyc = st % STEP3_CYCLE;
        notchOp = 0.28 * hitEnv;

        const replayEnd = 1.8;
        const divStart = 1.8;
        const divEnd = 2.65;
        const holdEnd = 7.8;

        // Progress hairline across both windows during replay
        if (cyc < replayEnd) {
          progOp = 0.9;
          progFrac = cyc / replayEnd;
        } else if (cyc < replayEnd + 0.55) {
          const k = (cyc - replayEnd) / 0.55;
          progOp = 0.9 * (1 - k);
          progFrac = 1;
          const winFlash = Math.sin(k * Math.PI);
          hWinOp = winFlash * 0.95;
          eWinOp = winFlash * 0.95;
          busOpH = 1;
          busUH = easeOutCubic(k);
          busOpE = 1;
          busUE = easeOutCubic(k);
        }

        // Division draw & slide-in progress (resets smoothly during 7.8 .. 8.5 s)
        let divT = 0;
        let resetT = 0;
        if (cyc >= divStart && cyc < divEnd) {
          divT = easeInOutCubic((cyc - divStart) / (divEnd - divStart));
        } else if (cyc >= divEnd && cyc < holdEnd) {
          divT = 1;
        } else if (cyc >= holdEnd) {
          resetT = easeInOutCubic((cyc - holdEnd) / (STEP3_CYCLE - holdEnd));
          divT = 1 - resetT;
        }

        const riseStarts = [2.65, 2.95, 3.25];
        const riseDurs   = [0.75, 0.92, 0.80];

        for (let i = 0; i < 3; i++) {
          const key = refs.channels[i].key;
          const s = chState[i];
          const targetR = hasData ? data.ratios[key] : 1;

          s.numOp = hasData ? 1 : 0;
          s.denOp = hasData ? 1 : 0;
          s.numOff = lerp(-6, 0, divT);
          s.denOff = lerp(4, 0, divT);
          s.divP = divT;

          let barProg = 0;
          let numDispProg = 0;
          if (cyc >= riseStarts[i] && cyc < holdEnd) {
            const rawP = clamp01((cyc - riseStarts[i]) / riseDurs[i]);
            barProg = easeOutBackSmall(rawP);
            numDispProg = easeOutCubic(rawP);
          } else if (cyc >= holdEnd) {
            barProg = 1 - resetT;
            numDispProg = 1 - resetT;
          }

          s.ratio = 1 + (targetR - 1) * barProg;
          if (key === 'k') {
            kCapOp = clamp01(numDispProg * 2.2);
          }

          if (hasData && numDispProg > 0.04) {
            s.valTxt = data.strRatio[key];
            s.valOp = clamp01(numDispProg * 4);
            if (key === 'k') {
              s.mode = 'accent';
              s.valCol = 'var(--sk-accent)';
              s.led = 'var(--sk-accent)';
            } else {
              s.mode = 'active';
              s.valCol = 'var(--sk-navy)';
              s.led = key === 'cf' ? 'var(--sk-blue-band)' : 'var(--sk-blue-mid)';
            }
          } else {
            s.valTxt = '–';
            s.valOp = 1;
            s.mode = 'base';
            s.valCol = 'var(--sk-navy)';
            s.led = divT > 0.5 ? 'var(--sk-blue-line)' : 'var(--sk-card)';
          }
        }
      } else {
        // Step 4: Continuous turning & replay; ratios hold steady and recompute ONLY at complete frame
        const cyc = st % STEP4_CYCLE;
        notchOp = 0.24 * hitEnv;

        if (cyc < STEP4_FRAME_FILL) {
          progOp = 0.9;
          progFrac = cyc / STEP4_FRAME_FILL;
        } else if (cyc < STEP4_FRAME_FILL + 0.55) {
          const k = (cyc - STEP4_FRAME_FILL) / 0.55;
          progOp = 0.9 * (1 - k);
          progFrac = 1;
          const winFlash = Math.sin(k * Math.PI);
          hWinOp = winFlash * 0.95;
          eWinOp = winFlash * 0.95;
        }

        // Brief packet transfer right at complete frame moment
        const pktStart = STEP4_FRAME_FILL;
        const pktDur = 0.62;
        if (cyc >= pktStart && cyc < pktStart + pktDur) {
          const u = (cyc - pktStart) / pktDur;
          busOpH = 1;
          busUH = easeOutCubic(u);
          busOpE = 1;
          busUE = easeOutCubic(u);
        }

        const arriveT = pktStart + pktDur;
        let pulseLed = false;
        let divFlashW = 3;
        if (cyc >= arriveT && cyc < arriveT + 0.48) {
          const u = (cyc - arriveT) / 0.48;
          pulseLed = u < 0.28;
          divFlashW = 3 + 1.6 * Math.sin(u * Math.PI) * (1 - u);
        }

        kCapOp = hasData ? 1 : 0;

        for (let i = 0; i < 3; i++) {
          const ch = refs.channels[i];
          const key = ch.key;
          const s = chState[i];
          const targetR = hasData ? data.ratios[key] : 1;

          // Launch tiny crisp packet pills at complete frame boundary
          if (hasData) {
            const p0 = pktStart + i * 0.06;
            const pDur = 0.48;
            if (cyc >= p0 && cyc < p0 + pDur) {
              const u = easeInOutCubic((cyc - p0) / pDur);
              const txH = ch.denX + refs.tokensHealthy[i].halfW - 10;
              const tyH = ch.denY - 14;
              const ptH = quadBezier(954, 486, (954 + txH) * 0.5, Math.min(640, (486 + tyH) * 0.5 + 24), txH, tyH, u);
              tokenH[i].x = ptH[0];
              tokenH[i].y = ptH[1];
              tokenH[i].op = Math.sin(u * Math.PI) * 0.92;

              const txE = ch.numX + refs.tokensEarly[i].halfW - 10;
              const tyE = ch.numY - 14;
              const ptE = quadBezier(954, 560, (954 + txE) * 0.5, Math.min(560, tyE) - 34, txE, tyE, u);
              tokenE[i].x = ptE[0];
              tokenE[i].y = ptE[1];
              tokenE[i].op = tokenH[i].op;
            }
          }

          s.ratio = targetR;
          s.numOff = 0;
          s.denOff = 0;
          s.numOp = hasData ? 1 : 0;
          s.denOp = hasData ? 1 : 0;
          s.divP = hasData ? 1 : 0;
          s.divW = divFlashW;
          s.valTxt = hasData ? data.strRatio[key] : '–';
          s.valOp = 1;

          if (key === 'k') {
            s.mode = 'accent';
            s.valCol = 'var(--sk-accent)';
            s.led = pulseLed ? 'var(--sk-card)' : 'var(--sk-accent)';
          } else {
            s.mode = 'active';
            s.valCol = 'var(--sk-navy)';
            s.led = pulseLed ? 'var(--sk-card)' : (key === 'cf' ? 'var(--sk-blue-band)' : 'var(--sk-blue-mid)');
          }
        }
      }

      // Apply recorder highlight windows & progress bars
      setAttr(refs.healthyWindow, 'opacity', hWinOp.toFixed(2));
      setAttr(refs.earlyWindow, 'opacity', eWinOp.toFixed(2));

      const progW = clamp01(progFrac) * (REC_W - 4);
      setAttr(refs.healthyProgGroup, 'opacity', progOp.toFixed(2));
      setAttr(refs.healthyProgBar, 'width', progW.toFixed(1));
      setAttr(refs.earlyProgGroup, 'opacity', progOp.toFixed(2));
      setAttr(refs.earlyProgBar, 'width', progW.toFixed(1));

      // Apply notch pass ripple & decaying orange burst window on early trace
      const notchScale = 0.88 + (1 - hitEnv) * 0.68;
      setAttr(refs.notchFlash, 'opacity', notchOp.toFixed(2));
      setAttr(refs.notchFlash, 'transform', 'translate(162 601) scale(' + notchScale.toFixed(2) + ')');

      const onsetX = REC_X_MAX - (cagePhase / BALL_STEP_DEG) * BURST_PERIOD * PX_PER_SAMPLE;
      const bgLeft = Math.max(REC_X_MIN, onsetX - 4);
      const bgRight = Math.min(REC_X_MAX, onsetX + BURST_HIGHLIGHT_PX);
      const bgW = Math.max(0, bgRight - bgLeft);
      setAttr(refs.earlyBurstBg, 'x', bgLeft.toFixed(1));
      setAttr(refs.earlyBurstBg, 'width', bgW.toFixed(1));
      setAttr(refs.earlyBurstBg, 'opacity', burstBgOp.toFixed(2));
      setAttr(refs.burstClipRect, 'x', bgLeft.toFixed(1));
      setAttr(refs.burstClipRect, 'width', bgW.toFixed(1));
      setAttr(refs.earlyBurstTrace, 'opacity', burstTraceOp.toFixed(2));

      // Apply mixing desk sliders, bars, divisions, readouts & LEDs
      for (let i = 0; i < 3; i++) {
        const ch = refs.channels[i];
        const s = chState[i];
        const numY = ch.numY + s.numOff;
        const denY = Math.min(642, ch.denY + s.denOff); // keep clear of Healthy = 1 dashed line at y=656
        updateChannelVisual(
          ch,
          s.ratio,
          s.mode,
          s.valTxt,
          s.valCol,
          s.valOp,
          numY,
          s.numOp,
          denY,
          s.denOp,
          s.divP,
          s.divW,
          s.led
        );
      }
      setAttr(refs.knobKAccent, 'opacity', kCapOp.toFixed(2));

      // Apply routing bus dots
      const pH = pointOnPolyline(BUS_HEALTHY_PTS, busUH);
      setAttr(refs.busDotHealthy, 'cx', pH[0].toFixed(1));
      setAttr(refs.busDotHealthy, 'cy', pH[1].toFixed(1));
      setAttr(refs.busDotHealthy, 'opacity', busOpH.toFixed(2));

      const pE = pointOnPolyline(BUS_EARLY_PTS, busUE);
      setAttr(refs.busDotEarly, 'cx', pE[0].toFixed(1));
      setAttr(refs.busDotEarly, 'cy', pE[1].toFixed(1));
      setAttr(refs.busDotEarly, 'opacity', busOpE.toFixed(2));

      // Apply flying value tokens
      for (let i = 0; i < refs.tokensHealthy.length; i++) {
        const th = refs.tokensHealthy[i];
        const sh = tokenH[i];
        setAttr(th.g, 'opacity', sh.op.toFixed(2));
        if (sh.op > 0.01) {
          setAttr(th.g, 'transform', 'translate(' + sh.x.toFixed(1) + ' ' + sh.y.toFixed(1) + ')');
        }
        const te = refs.tokensEarly[i];
        const se = tokenE[i];
        setAttr(te.g, 'opacity', se.op.toFixed(2));
        if (se.op > 0.01) {
          setAttr(te.g, 'transform', 'translate(' + se.x.toFixed(1) + ' ' + se.y.toFixed(1) + ')');
        }
      }
    },

    dispose() {
      cleanupDynamic();
      state.step = 0;
      state.stepStartedFallback = 0;
      state.lastT = 0;
    },
  });
})();

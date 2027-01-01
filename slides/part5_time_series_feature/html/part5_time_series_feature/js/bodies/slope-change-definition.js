Scene.register('slope-change-definition', (() => {
  const NS = 'http://www.w3.org/2000/svg';
  const ID = 'slope-change-definition';

  // Exact coordinate mapping matching the SVG geometry
  const X0 = 390;
  const DX = 240;
  const Y_ZERO = 582;
  const Y_SCALE = 32;
  const ROAD_THICK = 14;
  const BALL_R = 16;

  const SLOT_X = 1628;
  const SLOT_YS = [592, 532, 472]; // Slots 1, 2, 3 (bottom to top)
  const FLY_STARTS = [
    { x: 654, y: 454 },
    { x: 894, y: 466 },
    { x: 1134, y: 394 },
  ];

  const xOf = (i) => X0 + i * DX;
  const yOf = (v) => Y_ZERO - v * Y_SCALE;

  const clamp01 = (x) => (x < 0 ? 0 : x > 1 ? 1 : x);
  const lerp = (a, b, t) => a + (b - a) * t;
  const smoothstep = (t) => {
    const c = clamp01(t);
    return c * c * (3 - 2 * c);
  };
  const easeOutBack = (t) => {
    const c = clamp01(t);
    const c1 = 1.70158;
    const c3 = c1 + 1;
    return 1 + c3 * Math.pow(c - 1, 3) + c1 * Math.pow(c - 1, 2);
  };
  const quadBezier = (p0, p1, p2, t) => {
    const u = 1 - t;
    return u * u * p0 + 2 * u * t * p1 + t * t * p2;
  };

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      for (const k in attrs) {
        node.setAttribute(k, String(attrs[k]));
      }
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function fmtSigned(d) {
    if (d > 0) return '+' + d;
    if (d < 0) return '\u2212' + Math.abs(d);
    return '0';
  }

  // Build a small crisp direction arrow vector centered at (0, 0)
  function addDirArrow(parent, sign, scale) {
    const s = scale || 1;
    const ang = sign >= 0 ? -28 : 28;
    const g = el('g', { transform: `rotate(${ang}) scale(${s})` }, parent);
    const shaft = el('line', {
      x1: -18, y1: 0, x2: 10, y2: 0,
      stroke: 'var(--sk-navy)',
      'stroke-width': 4.5,
      'stroke-linecap': 'round',
    }, g);
    const head = el('polygon', {
      points: '20,0 5,-8.5 8.5,0 5,8.5',
      fill: sign >= 0 ? 'var(--sk-blue-mid)' : 'var(--sk-blue-band)',
      stroke: 'var(--sk-navy)',
      'stroke-width': 2.5,
      'stroke-linejoin': 'round',
    }, g);
    return { g, shaft, head };
  }

  // State shared across lifecycle hooks
  let ready = false;
  let currentStep = 1;
  let S = [];
  let diffs = [];
  let segAngles = [];
  let segLens = [];
  let cumLens = [];
  let reversals = [];

  // Cached DOM references
  let dom = null;
  let lastCountStr = '–';

  // Piecewise road elevation at any x in [xOf(0), xOf(n-1)]
  function roadYAtX(x) {
    const n = S.length;
    if (n === 0) return Y_ZERO;
    if (x <= xOf(0)) return yOf(S[0]);
    if (x >= xOf(n - 1)) return yOf(S[n - 1]);
    const f = (x - X0) / DX;
    const i = Math.min(n - 2, Math.max(0, Math.floor(f)));
    const u = f - i;
    return lerp(yOf(S[i]), yOf(S[i + 1]), u);
  }

  // Ball position, slope angle, arrow angle, and wheel rotation for progress u in [0, n-1]
  function sampleBall(u) {
    const maxU = S.length - 1;
    const uc = Math.max(0, Math.min(maxU, u));
    const seg = Math.min(maxU - 1, Math.floor(uc));
    const local = uc - seg;

    const px = lerp(xOf(seg), xOf(seg + 1), local);
    const py = lerp(yOf(S[seg]), yOf(S[seg + 1]), local);
    const slopeDeg = segAngles[seg];

    // Smoothly pivot the direction arrow vane across vertices so reversals read clearly
    let arrowDeg = slopeDeg;
    const pivotHalf = 0.14;
    if (seg > 0 && local < pivotHalf) {
      const k = smoothstep((local + pivotHalf) / (2 * pivotHalf));
      arrowDeg = lerp(segAngles[seg - 1], segAngles[seg], k);
    } else if (seg < maxU - 1 && local > 1 - pivotHalf) {
      const k = smoothstep((local - (1 - pivotHalf)) / (2 * pivotHalf));
      arrowDeg = lerp(segAngles[seg], segAngles[seg + 1], k);
    }

    // Distance rolled along segments -> exact no-slip wheel angle
    const dist = cumLens[seg] + local * segLens[seg];
    const wheelDeg = (dist / BALL_R) * (180 / Math.PI);

    return {
      x: px,
      y: py - BALL_R,
      slopeDeg,
      arrowDeg,
      wheelDeg,
    };
  }

  return {
    setup(api) {
      ready = false;
      currentStep = 1;
      lastCountStr = '–';

      if (typeof Signals === 'undefined' || !Signals || !Array.isArray(Signals.S) || Signals.S.length < 2) {
        return;
      }

      const slide = api.slide;
      const q = (suffix) => slide.querySelector(`#${ID}-${suffix}`);

      S = Signals.S.slice();
      const n = S.length;

      // Calculate successive differences, segment geometry, and reversals from Signals.S
      diffs = [];
      segAngles = [];
      segLens = [];
      cumLens = [0];
      for (let i = 0; i < n - 1; i++) {
        const d = S[i + 1] - S[i];
        diffs.push(d);
        const dy = yOf(S[i + 1]) - yOf(S[i]);
        segAngles.push((Math.atan2(dy, DX) * 180) / Math.PI);
        const len = Math.hypot(DX, dy);
        segLens.push(len);
        cumLens.push(cumLens[i] + len);
      }

      reversals = [];
      for (let i = 1; i < n - 1; i++) {
        const dPrev = diffs[i - 1];
        const dNext = diffs[i];
        if (dPrev !== 0 && dNext !== 0 && dPrev * dNext < 0) {
          reversals.push({
            idx: reversals.length,
            postIndex: i,
            x: xOf(i),
            y: yOf(S[i]),
            dPrev,
            dNext,
          });
        }
      }

      // 1. Mountain cross-section (#mountain)
      const gMountain = q('mountain');
      if (gMountain) {
        gMountain.replaceChildren();
        const pts = [[310, Y_ZERO]];
        for (let i = 0; i < n; i++) pts.push([xOf(i), yOf(S[i])]);
        pts.push([1436, Y_ZERO]);

        const polyStr = pts.map((p) => `${p[0]},${p[1]}`).join(' ');
        el('polygon', {
          points: polyStr,
          fill: 'var(--sk-pale-strong)',
        }, gMountain);

        // Flat second-tone sunlit facets on the left face of each ridge/peak
        for (let i = 0; i < n; i++) {
          const px = xOf(i);
          const py = yOf(S[i]);
          const prevX = i === 0 ? 310 : xOf(i - 1);
          const prevY = i === 0 ? Y_ZERO : yOf(S[i - 1]);
          if (i === 0 || S[i] > S[i - 1]) {
            const baseSplit = Math.min(1436, px + 36);
            const prevBase = i === 0 ? 310 : Math.min(1436, prevX + 24);
            el('polygon', {
              points: `${prevX},${prevY} ${px},${py} ${baseSplit},${Y_ZERO} ${prevBase},${Y_ZERO}`,
              fill: 'var(--sk-pale)',
            }, gMountain);
          }
        }

        // Interior geological crease lines from each post vertex down to base
        let creaseD = '';
        for (let i = 0; i < n; i++) {
          const px = xOf(i);
          const py = yOf(S[i]);
          const bx = px + (i % 2 === 1 ? 36 : -26);
          creaseD += `M${px} ${py} L${bx} ${Y_ZERO} `;
        }
        el('path', {
          d: creaseD.trim(),
          fill: 'none',
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 2,
        }, gMountain);

        // Mountain silhouette outline (excluding bottom base line)
        let ridgeD = `M310 ${Y_ZERO} `;
        for (let i = 0; i < n; i++) ridgeD += `L${xOf(i)} ${yOf(S[i])} `;
        ridgeD += `L1436 ${Y_ZERO}`;
        el('path', {
          d: ridgeD,
          fill: 'none',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 3.5,
          'stroke-linejoin': 'round',
        }, gMountain);
      }

      // 2. Paved road deck (#road)
      const gRoad = q('road');
      if (gRoad) {
        gRoad.replaceChildren();
        const topPts = [];
        const botPts = [];
        for (let i = 0; i < n; i++) {
          topPts.push(`${xOf(i)},${yOf(S[i])}`);
          botPts.unshift(`${xOf(i)},${yOf(S[i]) + ROAD_THICK}`);
        }
        // Main asphalt body
        el('polygon', {
          points: topPts.concat(botPts).join(' '),
          fill: 'var(--sk-blue-band)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 4,
          'stroke-linejoin': 'round',
        }, gRoad);

        // Lighter top shoulder strip (flat second tone)
        let shoulderD = '';
        for (let i = 0; i < n; i++) {
          shoulderD += (i === 0 ? 'M' : 'L') + `${xOf(i)} ${yOf(S[i]) + 2.5} `;
        }
        el('path', {
          d: shoulderD.trim(),
          fill: 'none',
          stroke: 'var(--sk-blue-mid)',
          'stroke-width': 3.5,
          'stroke-linejoin': 'round',
        }, gRoad);

        // Dashed white highway centerline
        let centerD = '';
        for (let i = 0; i < n; i++) {
          centerD += (i === 0 ? 'M' : 'L') + `${xOf(i)} ${yOf(S[i]) + ROAD_THICK * 0.55} `;
        }
        el('path', {
          d: centerD.trim(),
          fill: 'none',
          stroke: 'var(--sk-card)',
          'stroke-width': 2.5,
          'stroke-dasharray': '14 12',
          'stroke-linecap': 'round',
        }, gRoad);
      }

      // 3. Y-axis ticks & labels (#y-ticks)
      const gYTicks = q('y-ticks');
      if (gYTicks) {
        gYTicks.replaceChildren();
        const tickSpecs = [
          { v: 0, label: '0', plateX: 238, plateW: 42 },
          { v: 2, label: '2', plateX: 238, plateW: 42 },
          { v: 5, label: '5 m/s²', plateX: 126, plateW: 154 },
        ];
        for (let i = 0; i < tickSpecs.length; i++) {
          const tk = tickSpecs[i];
          const ty = yOf(tk.v);
          el('line', {
            x1: 284, y1: ty, x2: 296, y2: ty,
            stroke: 'var(--sk-navy)',
            'stroke-width': 3.5,
            'stroke-linecap': 'round',
          }, gYTicks);

          // White plate so tick text stays clean over the distant alpine ridge
          el('rect', {
            x: tk.plateX,
            y: ty - 24,
            width: tk.plateW,
            height: 46,
            rx: 8,
            fill: 'var(--sk-card)',
          }, gYTicks);

          const txt = el('text', {
            x: 272,
            y: ty + 14,
            'text-anchor': 'end',
            'font-family': 'inherit',
            'font-weight': '650',
            'font-size': '40',
            fill: 'var(--sk-navy)',
          }, gYTicks);
          txt.textContent = tk.label;
        }
      }

      // 4. Five steel mountain-road marker piers (#posts)
      const gPosts = q('posts');
      const postHubs = [];
      if (gPosts) {
        gPosts.replaceChildren();
        for (let i = 0; i < n; i++) {
          const px = xOf(i);
          const py = yOf(S[i]);
          const pierTop = py + ROAD_THICK;
          const pierH = Math.max(4, Y_ZERO - pierTop);

          // Vertical steel pier
          el('rect', {
            x: px - 5,
            y: pierTop,
            width: 10,
            height: pierH,
            fill: 'var(--sk-pale)',
            stroke: 'var(--sk-navy)',
            'stroke-width': 3,
          }, gPosts);

          // Pier rivet detail for taller columns
          if (pierH > 46) {
            el('line', {
              x1: px, y1: pierTop + 8, x2: px, y2: Y_ZERO - 10,
              stroke: 'var(--sk-pale-border)',
              'stroke-width': 2,
              'stroke-dasharray': '4 8',
            }, gPosts);
          }

          // Base flange & anchor bolts at zero datum
          el('rect', {
            x: px - 15,
            y: Y_ZERO - 8,
            width: 30,
            height: 8,
            rx: 2,
            fill: 'var(--sk-blue-line)',
            stroke: 'var(--sk-navy)',
            'stroke-width': 2.5,
          }, gPosts);
          el('circle', { cx: px - 10, cy: Y_ZERO - 4, r: 1.8, fill: 'var(--sk-card)' }, gPosts);
          el('circle', { cx: px + 10, cy: Y_ZERO - 4, r: 1.8, fill: 'var(--sk-card)' }, gPosts);

          // Top road hub marker dot
          el('circle', {
            cx: px,
            cy: py,
            r: 8,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-navy)',
            'stroke-width': 3.5,
          }, gPosts);
          const innerDot = el('circle', {
            cx: px,
            cy: py,
            r: 3.4,
            fill: 'var(--sk-blue-band)',
          }, gPosts);
          postHubs.push(innerDot);
        }
      }

      // 5. Four step-direction tiles (#dir-tiles)
      const gTiles = q('dir-tiles');
      const dirTiles = [];
      if (gTiles) {
        gTiles.replaceChildren();
        for (let i = 0; i < diffs.length; i++) {
          const d = diffs[i];
          const cx = (xOf(i) + xOf(i + 1)) / 2; // 510, 750, 990, 1230
          const cy = 625;
          const tileW = 196;
          const tileH = 46;

          const g = el('g', { opacity: '1' }, gTiles);
          const rect = el('rect', {
            x: cx - tileW / 2,
            y: cy - tileH / 2,
            width: tileW,
            height: tileH,
            rx: 10,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-blue-line)',
            'stroke-width': 3,
          }, g);

          // Direction arrow on left half of tile
          const arrowWrap = el('g', { transform: `translate(${cx - 48} ${cy})` }, g);
          const arrow = addDirArrow(arrowWrap, d, 1.0);

          // Signed step value on right half of tile (40px minimum)
          const txt = el('text', {
            x: cx + 28,
            y: cy + 14,
            'text-anchor': 'middle',
            'font-family': 'inherit',
            'font-weight': '650',
            'font-size': '40',
            fill: 'var(--sk-navy)',
          }, g);
          txt.textContent = fmtSigned(d);

          dirTiles.push({ g, rect, arrow, txt, sign: d >= 0 ? 1 : -1 });
        }
      }

      // 6. Three opposite-neighbour brackets (#brackets)
      const gBrackets = q('brackets');
      const brackets = [];
      if (gBrackets) {
        gBrackets.replaceChildren();
        for (let r = 0; r < reversals.length; r++) {
          const rx = reversals[r].x;
          const bg = el('g', { opacity: '0' }, gBrackets);
          el('path', {
            d: `M${rx - 66} 650 L${rx - 66} 662 L${rx + 66} 662 L${rx + 66} 650`,
            fill: 'none',
            stroke: 'var(--sk-accent)',
            'stroke-width': 3.5,
            'stroke-linecap': 'round',
            'stroke-linejoin': 'round',
          }, bg);
          el('circle', {
            cx: rx,
            cy: 662,
            r: 4,
            fill: 'var(--sk-accent)',
            stroke: 'var(--sk-navy)',
            'stroke-width': 2,
          }, bg);
          brackets.push(bg);
        }
      }

      // 7. Five white-plated sample value labels (#sample-values)
      const gSampleVals = q('sample-values');
      if (gSampleVals) {
        gSampleVals.replaceChildren();
        for (let i = 0; i < n; i++) {
          const px = xOf(i);
          const py = yOf(S[i]);
          const roadBot = py + ROAD_THICK;
          const belowSpace = Y_ZERO - roadBot;
          // Place cleanly on pier below road when room permits; above post 1 (S=1) in open sky
          const cy = belowSpace >= 48 ? roadBot + belowSpace * 0.5 : py - 70;

          el('rect', {
            x: px - 21,
            y: cy - 21,
            width: 42,
            height: 42,
            rx: 8,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-pale-border)',
            'stroke-width': 1.8,
          }, gSampleVals);

          const txt = el('text', {
            x: px,
            y: cy + 14,
            'text-anchor': 'middle',
            'font-family': 'inherit',
            'font-weight': '650',
            'font-size': '40',
            fill: 'var(--sk-navy)',
          }, gSampleVals);
          txt.textContent = String(S[i]);
        }
      }

      // 8. Counter ticks 0, 1, 2, 3 (#counter-ticks)
      const gCounterTicks = q('counter-ticks');
      if (gCounterTicks) {
        gCounterTicks.replaceChildren();
        const cTicks = [
          { label: '0', ty: 645, textY: 659, x1: 1534, x2: 1540 },
          { label: '1', ty: 592, textY: 606, x1: 1540, x2: 1554 },
          { label: '2', ty: 532, textY: 546, x1: 1540, x2: 1554 },
          { label: '3', ty: 472, textY: 486, x1: 1540, x2: 1554 },
        ];
        for (let i = 0; i < cTicks.length; i++) {
          const ct = cTicks[i];
          el('line', {
            x1: ct.x1, y1: ct.ty, x2: ct.x2, y2: ct.ty,
            stroke: 'var(--sk-navy)',
            'stroke-width': 3.5,
            'stroke-linecap': 'round',
          }, gCounterTicks);
          const txt = el('text', {
            x: 1528,
            y: ct.textY,
            'text-anchor': 'end',
            'font-family': 'inherit',
            'font-weight': '650',
            'font-size': '40',
            fill: 'var(--sk-navy)',
          }, gCounterTicks);
          txt.textContent = ct.label;
        }
      }

      // 9. Flying opposed arrow pairs (#travel-arrows)
      const gTravelArrows = q('travel-arrows');
      const travelArrows = [];
      if (gTravelArrows) {
        gTravelArrows.replaceChildren();
        for (let r = 0; r < reversals.length; r++) {
          const rev = reversals[r];
          const tg = el('g', {
            transform: `translate(${rev.x} 625)`,
            opacity: '0',
          }, gTravelArrows);

          el('rect', {
            x: -54, y: -20, width: 108, height: 40, rx: 12,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-accent)',
            'stroke-width': 3.5,
          }, tg);

          const leftWrap = el('g', { transform: 'translate(-24 0)' }, tg);
          const aL = addDirArrow(leftWrap, rev.dPrev, 0.78);
          aL.head.setAttribute('fill', 'var(--sk-accent)');

          const rightWrap = el('g', { transform: 'translate(24 0)' }, tg);
          const aR = addDirArrow(rightWrap, rev.dNext, 0.78);
          aR.head.setAttribute('fill', 'var(--sk-accent)');

          travelArrows.push(tg);
        }
      }

      dom = {
        stencilBg: q('stencil-bg'),
        stencil: q('stencil'),
        stencilGuide: q('stencil-guide'),
        ball: q('ball'),
        ballShadow: q('ball-shadow'),
        ballWheel: q('ball-wheel'),
        ballArrow: q('ball-arrow'),
        zeroLine: q('zero-line'),
        countValue: q('count-value'),
        postFlags: [q('flag-1'), q('flag-2'), q('flag-3')],
        slotFlags: [q('slot-flag-1'), q('slot-flag-2'), q('slot-flag-3')],
        flyFlags: [q('fly-flag-1'), q('fly-flag-2'), q('fly-flag-3')],
        postHubs,
        dirTiles,
        brackets,
        travelArrows,
      };

      ready = true;
    },

    step(n) {
      currentStep = Math.max(1, Math.min(3, n || 1));
    },

    draw(api, t) {
      if (!ready || !dom) return;

      const stepStart = typeof api.stepStarted === 'number' ? api.stepStarted : 0;
      const elapsed = Math.max(0, t - stepStart);
      const isStep1 = currentStep === 1;
      const isStep3 = currentStep === 3;

      // Cycle timings: 8.0s for Step 1 (first pair), 9.2s for Steps 2 & 3 (full S window)
      const cycleDur = isStep1 ? 8.0 : 9.2;
      const tau = elapsed % cycleDur;

      // Determine ball progress u along posts 0..4, stencil offset, and reversal trigger times
      let ballU = 0;
      let ballOpacity = 1;
      let stencilDx = 0;
      let activeReversals = 0;
      let triggerTimes = [];

      if (isStep1) {
        // Step 1: advance across segments 0 (+2) and 1 (-1) around post 2 (x=630)
        // 0.0-1.4s: u 0->1 | 1.4-2.8s: u 1->2 | 2.8-7.2s: hold (4.4s) | 7.2-8.0s: clean reset
        activeReversals = 1;
        triggerTimes = [1.4];
        stencilDx = 0;

        if (tau < 2.8) {
          ballU = (tau / 2.8) * 2.0;
        } else if (tau < 7.2) {
          // Gentle alive settle oscillation at Post 3
          ballU = 2.0 + Math.sin((tau - 2.8) * 2.2) * 0.012;
        } else {
          // Smooth fade-out and re-entry for seamless loop
          const wrapP = (tau - 7.2) / 0.8;
          if (wrapP < 0.5) {
            ballU = 2.0;
            ballOpacity = 1 - smoothstep(wrapP * 2);
          } else {
            ballU = 0;
            ballOpacity = smoothstep((wrapP - 0.5) * 2);
          }
        }
      } else {
        // Steps 2 & 3: full S window across all 4 segments (+2, -1, +3, -1)
        // 0.0-1.1s: seg 0 | 1.1-2.2s: seg 1 | 2.2-3.4s: seg 2 | 3.4-4.5s: seg 3
        // 4.5-8.4s: hold (3.9s >= 2.5s min) | 8.4-9.2s: smooth wrap
        activeReversals = reversals.length;
        triggerTimes = [1.1, 2.2, 3.4];

        if (tau < 1.1) {
          ballU = tau / 1.1;
          stencilDx = 0;
        } else if (tau < 2.2) {
          ballU = 1 + (tau - 1.1) / 1.1;
          stencilDx = lerp(0, DX, smoothstep((tau - 1.55) / 0.65));
        } else if (tau < 3.4) {
          ballU = 2 + (tau - 2.2) / 1.2;
          stencilDx = lerp(DX, DX * 2, smoothstep((tau - 2.7) / 0.65));
        } else if (tau < 4.5) {
          ballU = 3 + (tau - 3.4) / 1.1;
          stencilDx = DX * 2;
        } else if (tau < 8.4) {
          ballU = 4.0 + Math.sin((tau - 4.5) * 2.1) * 0.012;
          stencilDx = DX * 2;
        } else {
          const wrapP = (tau - 8.4) / 0.8;
          stencilDx = lerp(DX * 2, 0, smoothstep(wrapP));
          if (wrapP < 0.5) {
            ballU = 4.0;
            ballOpacity = 1 - smoothstep(wrapP * 2);
          } else {
            ballU = 0;
            ballOpacity = smoothstep((wrapP - 0.5) * 2);
          }
        }
      }

      // Fade factor during the final 0.55s reset phase so items clear cleanly before loop restart
      const resetStart = cycleDur - 0.65;
      const resetFade = tau > resetStart ? 1 - smoothstep((tau - resetStart) / 0.5) : 1;

      // Update ball & direction arrow
      const b = sampleBall(ballU);
      dom.ball.setAttribute('transform', `translate(${b.x.toFixed(2)} ${b.y.toFixed(2)})`);
      dom.ball.setAttribute('opacity', ballOpacity.toFixed(3));
      dom.ballShadow.setAttribute('transform', `rotate(${b.slopeDeg.toFixed(2)} 0 16)`);
      dom.ballWheel.setAttribute('transform', `rotate(${b.wheelDeg.toFixed(2)})`);
      dom.ballArrow.setAttribute('transform', `rotate(${b.arrowDeg.toFixed(2)})`);

      // Update sliding stencil & vertical guide terminating exactly on the road
      const stencilX = 630 + stencilDx;
      const guideTopY = roadYAtX(stencilX);
      dom.stencilBg.setAttribute('transform', `translate(${stencilDx.toFixed(2)} 0)`);
      dom.stencil.setAttribute('transform', `translate(${stencilDx.toFixed(2)} 0)`);
      dom.stencilGuide.setAttribute('y2', guideTopY.toFixed(2));

      // Update Step 3 calm emphasis on zero line (distinguishing turns from zero crossings)
      if (dom.zeroLine) {
        if (isStep3) {
          const pulse = 4 + 1.2 * (0.5 + 0.5 * Math.sin(t * 2.4));
          dom.zeroLine.setAttribute('stroke-width', pulse.toFixed(2));
        } else {
          dom.zeroLine.setAttribute('stroke-width', '4');
        }
      }

      // Update 4 step-direction tiles
      for (let i = 0; i < dom.dirTiles.length; i++) {
        const tile = dom.dirTiles[i];
        const segReached = ballU >= i + 0.08;
        const inStencil =
          (stencilDx < DX * 0.5 && (i === 0 || i === 1)) ||
          (stencilDx >= DX * 0.5 && stencilDx < DX * 1.5 && (i === 1 || i === 2)) ||
          (stencilDx >= DX * 1.5 && (i === 2 || i === 3));

        let op = 1;
        if (isStep1 && i >= 2) {
          op = 0;
        } else if (!segReached && tau < resetStart) {
          op = 0.62;
        }

        const highlight = inStencil && segReached && tau < resetStart;
        tile.g.setAttribute('opacity', op.toFixed(3));
        tile.rect.setAttribute('stroke', highlight ? 'var(--sk-accent)' : 'var(--sk-blue-line)');
        tile.rect.setAttribute('stroke-width', highlight ? '3.5' : '3');
        tile.arrow.head.setAttribute(
          'fill',
          highlight
            ? 'var(--sk-accent)'
            : tile.sign > 0
              ? 'var(--sk-blue-mid)'
              : 'var(--sk-blue-band)'
        );
      }

      // Update post hubs, brackets, spring-up flags, flying opposed arrows, flying flags, and counter slots
      let dockedCount = 0;
      const flyDur = 0.95;

      // Reset non-reversal post hubs
      for (let p = 0; p < dom.postHubs.length; p++) {
        dom.postHubs[p].setAttribute('fill', 'var(--sk-blue-band)');
      }

      for (let r = 0; r < reversals.length; r++) {
        const rev = reversals[r];
        const postFlag = dom.postFlags[r];
        const slotFlag = dom.slotFlags[r];
        const flyFlag = dom.flyFlags[r];
        const bracket = dom.brackets[r];
        const travelArrow = dom.travelArrows[r];

        const enabled = r < activeReversals;
        const trigT = enabled ? triggerTimes[r] : 999;
        const dtTrig = tau - trigT;

        if (!enabled || dtTrig < 0) {
          if (postFlag) postFlag.setAttribute('opacity', '0');
          if (slotFlag) slotFlag.setAttribute('opacity', '0');
          if (flyFlag) flyFlag.setAttribute('opacity', '0');
          if (bracket) bracket.setAttribute('opacity', '0');
          if (travelArrow) travelArrow.setAttribute('opacity', '0');
          continue;
        }

        // Highlight reversal post hub in orange
        if (dom.postHubs[rev.postIndex]) {
          dom.postHubs[rev.postIndex].setAttribute('fill', resetFade > 0.4 ? 'var(--sk-accent)' : 'var(--sk-blue-band)');
        }

        // 1. Opposite-neighbour bracket snaps in at stencil
        if (bracket) {
          const bOp = smoothstep(dtTrig / 0.25) * resetFade;
          bracket.setAttribute('opacity', bOp.toFixed(3));
        }

        // 2. Post flag springs up with elastic overshoot and gentle continuous breeze flutter
        if (postFlag) {
          const springP = clamp01(dtTrig / 0.42);
          const sc = springP < 1 ? easeOutBack(springP) : 1;
          const flutter = Math.sin(t * 3.6 + r * 1.9) * 2.6 * smoothstep(dtTrig / 0.5);
          postFlag.setAttribute(
            'transform',
            `translate(${rev.x} ${rev.y}) scale(${sc.toFixed(3)}) rotate(${flutter.toFixed(2)})`
          );
          postFlag.setAttribute('opacity', (clamp01(dtTrig / 0.14) * resetFade).toFixed(3));
        }

        // 3. Opposed arrow pair travels from stencil across to counter slot
        const flightP = dtTrig / flyDur;
        const slotY = SLOT_YS[r];

        if (travelArrow) {
          if (flightP >= 0 && flightP <= 1 && resetFade > 0.05) {
            const k = smoothstep(flightP);
            const ax = quadBezier(rev.x, (rev.x + SLOT_X) * 0.5, SLOT_X, k);
            const ay = quadBezier(625, Math.min(580, slotY - 10), slotY, k);
            const aScale = lerp(1.0, 0.72, k);
            const aOp = (flightP < 0.12 ? flightP / 0.12 : flightP > 0.82 ? (1 - flightP) / 0.18 : 1) * resetFade;
            travelArrow.setAttribute(
              'transform',
              `translate(${ax.toFixed(2)} ${ay.toFixed(2)}) scale(${aScale.toFixed(3)})`
            );
            travelArrow.setAttribute('opacity', clamp01(aOp).toFixed(3));
          } else {
            travelArrow.setAttribute('opacity', '0');
          }
        }

        // 4. Flying flag badge arcs from post to its counter slot
        const flagDelay = 0.14;
        const flagP = (dtTrig - flagDelay) / (flyDur - flagDelay);
        const startPt = FLY_STARTS[r];

        if (flyFlag) {
          if (flagP >= 0 && flagP < 1 && resetFade > 0.05) {
            const k = smoothstep(flagP);
            const ctrlX = (startPt.x + SLOT_X) * 0.5;
            const ctrlY = Math.min(startPt.y, slotY) - (r === 2 ? 26 : 132);
            const fx = quadBezier(startPt.x, ctrlX, SLOT_X, k);
            const fy = quadBezier(startPt.y, ctrlY, slotY, k);
            const tilt = Math.sin(k * Math.PI) * -10;
            const fOp = (flagP < 0.12 ? flagP / 0.12 : 1) * resetFade;
            flyFlag.setAttribute(
              'transform',
              `translate(${fx.toFixed(2)} ${fy.toFixed(2)}) rotate(${tilt.toFixed(2)})`
            );
            flyFlag.setAttribute('opacity', clamp01(fOp).toFixed(3));
          } else {
            flyFlag.setAttribute('opacity', '0');
          }
        }

        // 5. Docked flag settles into counter slot once flight completes
        if (slotFlag) {
          if (dtTrig >= flyDur) {
            dockedCount++;
            const dockDt = dtTrig - flyDur;
            const pop = dockDt < 0.35 ? easeOutBack(dockDt / 0.35) : 1;
            const settleY = slotY + (dockDt < 0.35 ? (1 - pop) * 5 : 0);
            slotFlag.setAttribute(
              'transform',
              `translate(${SLOT_X} ${settleY.toFixed(2)}) scale(${pop.toFixed(3)})`
            );
            slotFlag.setAttribute('opacity', resetFade.toFixed(3));
          } else {
            slotFlag.setAttribute('opacity', '0');
          }
        }
      }

      // Update large calculated result readout ("–" until first reversal docks)
      const countStr = dockedCount > 0 && resetFade > 0.25 ? String(dockedCount) : '–';
      if (countStr !== lastCountStr) {
        dom.countValue.textContent = countStr;
        lastCountStr = countStr;
      }
    },

    dispose() {
      ready = false;
      dom = null;
      S = [];
      diffs = [];
      segAngles = [];
      segLens = [];
      cumLens = [];
      reversals = [];
      lastCountStr = '–';
    },
  };
})());

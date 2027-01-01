Scene.register('deadband-definition', (function () {
  const NS = 'http://www.w3.org/2000/svg';
  const THRESH = 2;

  // Shared coordinate mappings
  const Y_ZERO = 644;
  const PX_PER_UNIT = 38;
  const WAGON_DX = 150;
  const SHOE_LEFT_X = 1065;
  const SHOE_RIGHT_X = 1215;
  const BARRIER_CENTER_X = 1140;
  const WHEEL_R = 7;

  function yMag(v) {
    return Y_ZERO - v * PX_PER_UNIT;
  }

  function xS(i) {
    return 1373 + i * 92;
  }

  function yS(v) {
    return 414 - v * 22;
  }

  function clamp(v, lo, hi) {
    return v < lo ? lo : v > hi ? hi : v;
  }

  function smoothstep(t) {
    const c = clamp(t, 0, 1);
    return c * c * (3 - 2 * c);
  }

  function lerp(a, b, t) {
    return a + (b - a) * t;
  }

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

  let state = null;

  return {
    setup(api) {
      const root = api.slide;
      if (!root) return;

      const sTraceG = root.querySelector('#deadband-definition-s-trace');
      const turnMarker = root.querySelector('#deadband-definition-turn-marker');
      const wagonsG = root.querySelector('#deadband-definition-wagons');
      const pairYoke = root.querySelector('#deadband-definition-pair-yoke');
      const beamLeft = root.querySelector('#deadband-definition-beam-left');
      const beamRight = root.querySelector('#deadband-definition-beam-right');
      const releasePin = root.querySelector('#deadband-definition-release-pin');
      const rocker = root.querySelector('#deadband-definition-rocker');
      const gapIndicator = root.querySelector('#deadband-definition-gap-indicator');
      const gateArm = root.querySelector('#deadband-definition-gate-arm');
      const tallyCrank = root.querySelector('#deadband-definition-tally-crank');
      const tallyText = root.querySelector('#deadband-definition-tally');

      if (!sTraceG || !wagonsG) return;

      sTraceG.textContent = '';
      wagonsG.textContent = '';

      if (typeof Signals === 'undefined' || !Signals.S || Signals.S.length < 3) {
        state = null;
        return;
      }

      const S = Signals.S;
      const diffs = [];
      const mags = [];
      for (let i = 0; i < S.length - 1; i++) {
        const d = S[i + 1] - S[i];
        diffs.push(d);
        mags.push(Math.abs(d));
      }

      // Compute candidate pairs (turns at interior samples 1 .. S.length-2)
      // On the left-to-right rail, step i is ahead (right) of step i+1:
      // when pair p is centered at BARRIER_CENTER_X (1140),
      // step p sits under the right shoe (1215) and step p+1 sits under the left shoe (1065).
      const pairs = [];
      let qualifyingCount = 0;
      for (let p = 0; p < mags.length - 1; p++) {
        const isReversal = diffs[p] * diffs[p + 1] < 0;
        const rightOk = mags[p] >= THRESH;
        const leftOk = mags[p + 1] >= THRESH;
        const qualifies = isReversal && rightOk && leftOk;
        if (qualifies) qualifyingCount++;
        pairs.push({
          index: p,
          turnSampleIndex: p + 1,
          rightStep: p,
          leftStep: p + 1,
          rightMag: mags[p],
          leftMag: mags[p + 1],
          isReversal: isReversal,
          rightOk: rightOk,
          leftOk: leftOk,
          qualifies: qualifies,
          headX: SHOE_RIGHT_X + p * WAGON_DX
        });
      }

      // Build small-stepped trace of S in top-right panel
      const sSegments = [];
      const sDots = [];

      for (let i = 0; i < S.length; i++) {
        const px = xS(i);
        const py = yS(S[i]);
        el('line', {
          x1: px,
          y1: 414,
          x2: px,
          y2: py,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 2.5,
          'stroke-linecap': 'round'
        }, sTraceG);
      }

      for (let i = 0; i < S.length - 1; i++) {
        const seg = el('line', {
          x1: xS(i),
          y1: yS(S[i]),
          x2: xS(i + 1),
          y2: yS(S[i + 1]),
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 4,
          'stroke-linecap': 'round'
        }, sTraceG);
        sSegments.push(seg);
      }

      for (let i = 0; i < S.length; i++) {
        const dot = el('circle', {
          cx: xS(i),
          cy: yS(S[i]),
          r: 7,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3.5
        }, sTraceG);
        sDots.push(dot);
      }

      // Build one wagon per step magnitude from Signals.S
      const wagons = [];
      for (let i = 0; i < mags.length; i++) {
        const m = mags[i];
        const barH = m * PX_PER_UNIT;
        const barTop = yMag(m);

        const g = el('g', { transform: 'translate(0 0)' }, wagonsG);

        // Magnitude bar (exact height from yMag)
        const barRect = el('rect', {
          x: -32,
          y: barTop,
          width: 64,
          height: barH,
          rx: 5,
          fill: 'var(--sk-pale)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 4,
          'stroke-linejoin': 'round'
        }, g);

        // Subtle top bevel detail inside bar
        if (barH >= 76) {
          el('line', {
            x1: -22,
            y1: barTop + 6,
            x2: 22,
            y2: barTop + 6,
            stroke: 'var(--sk-pale-border)',
            'stroke-width': 2.5,
            'stroke-linecap': 'round'
          }, g);
        }

        // Magnitude value (40 px, fits cleanly inside bar down to height 1)
        const label = el('text', {
          x: 0,
          y: barTop + barH / 2,
          'dominant-baseline': 'central',
          'text-anchor': 'middle',
          'font-family': 'inherit',
          'font-size': 40,
          'font-weight': 650,
          fill: 'var(--sk-navy)'
        }, g);
        label.textContent = String(m);

        // Wagon chassis resting at deck height Y_ZERO = 644
        el('rect', {
          x: -44,
          y: Y_ZERO,
          width: 88,
          height: 11,
          rx: 3,
          fill: 'var(--sk-blue-band)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3.5,
          'stroke-linejoin': 'round'
        }, g);

        // Side bumpers
        el('rect', {
          x: -48,
          y: Y_ZERO + 2,
          width: 5,
          height: 7,
          rx: 1.5,
          fill: 'var(--sk-navy)'
        }, g);
        el('rect', {
          x: 43,
          y: Y_ZERO + 2,
          width: 5,
          height: 7,
          rx: 1.5,
          fill: 'var(--sk-navy)'
        }, g);

        // Center coupling pin socket
        el('circle', {
          cx: 0,
          cy: Y_ZERO + 6,
          r: 3,
          fill: 'var(--sk-pale)'
        }, g);

        // Two spoked wheels touching the steel rail at y = 663
        const wheels = [];
        const wheelXs = [-24, 24];
        for (let w = 0; w < 2; w++) {
          const wg = el('g', {
            transform: 'translate(' + wheelXs[w] + ' 656)'
          }, g);
          el('circle', {
            cx: 0,
            cy: 0,
            r: WHEEL_R,
            fill: 'var(--sk-card)',
            stroke: 'var(--sk-navy)',
            'stroke-width': 3
          }, wg);
          el('line', {
            x1: -5,
            y1: 0,
            x2: 5,
            y2: 0,
            stroke: 'var(--sk-blue-line)',
            'stroke-width': 2,
            'stroke-linecap': 'round'
          }, wg);
          el('circle', {
            cx: 0,
            cy: 0,
            r: 2,
            fill: 'var(--sk-navy)'
          }, wg);
          wheels.push({ g: wg, cx: wheelXs[w] });
        }

        wagons.push({
          index: i,
          mag: m,
          g: g,
          barRect: barRect,
          wheels: wheels
        });
      }

      state = {
        S: S,
        diffs: diffs,
        mags: mags,
        pairs: pairs,
        qualifyingCount: qualifyingCount,
        step: 1,
        lastTally: '–',
        els: {
          turnMarker: turnMarker,
          wagonsG: wagonsG,
          pairYoke: pairYoke,
          beamLeft: beamLeft,
          beamRight: beamRight,
          releasePin: releasePin,
          rocker: rocker,
          gapIndicator: gapIndicator,
          gateArm: gateArm,
          tallyCrank: tallyCrank,
          tallyText: tallyText
        },
        sSegments: sSegments,
        sDots: sDots,
        wagons: wagons
      };
    },

    step(n, api) {
      if (!state) return;
      state.step = n;
    },

    draw(api, t, dt) {
      if (!state) return;

      const u = Math.max(0, t - (api.stepStarted || 0));
      const step = state.step || 1;
      const pairs = state.pairs;
      const lastPairIdx = pairs.length - 1;
      const p0X = pairs[0].headX; // 1215
      const p1X = pairs[Math.min(1, lastPairIdx)].headX; // 1365
      const p2X = pairs[lastPairIdx].headX; // 1515

      let headX = p0X;
      let trainOpacity = 1;
      let activePairIdx = 0;
      let testStrength = 0; // 0..1 while pair is centered and testing under barrier
      let showTally = false;
      let crankAngle = 0;
      let turnPos = 0; // continuous pair index 0..2 for smooth turn-marker glide

      if (step === 1) {
        // 9.0 s repeating cycle: roll in -> test pair 0 -> pair 1 -> pair 2 -> exit & wrap
        const DUR = 9.0;
        const cycle = Math.floor(u / DUR);
        const c = u - cycle * DUR;

        if (c < 0.7) {
          const k = smoothstep(c / 0.7);
          headX = lerp(960, p0X, k);
          trainOpacity = cycle === 0 ? 1 : smoothstep(c / 0.35);
          activePairIdx = 0;
          turnPos = 0;
          testStrength = smoothstep((c - 0.45) / 0.25);
        } else if (c < 2.6) {
          headX = p0X;
          activePairIdx = 0;
          turnPos = 0;
          testStrength = 1;
        } else if (c < 3.4) {
          const k = smoothstep((c - 2.6) / 0.8);
          headX = lerp(p0X, p1X, k);
          activePairIdx = k < 0.5 ? 0 : 1;
          turnPos = k;
          testStrength = 0;
        } else if (c < 5.3) {
          headX = p1X;
          activePairIdx = 1;
          turnPos = 1;
          testStrength = 1;
        } else if (c < 6.1) {
          const k = smoothstep((c - 5.3) / 0.8);
          headX = lerp(p1X, p2X, k);
          activePairIdx = k < 0.5 ? 1 : 2;
          turnPos = 1 + k;
          testStrength = 0;
        } else if (c < 8.1) {
          headX = p2X;
          activePairIdx = 2;
          turnPos = 2;
          testStrength = 1;
        } else {
          const k = smoothstep((c - 8.1) / 0.9);
          headX = lerp(p2X, p2X + 210, k);
          trainOpacity = 1 - smoothstep((c - 8.45) / 0.55);
          activePairIdx = 2;
          turnPos = 2;
          testStrength = 0;
        }
        showTally = false;
      } else if (step === 2) {
        // Last candidate pair tests, passes the ruler, tally settles to 0 and holds >= 2.5 s
        const DUR = 8.4;
        const cycle = Math.floor(u / DUR);
        const c = u - cycle * DUR;

        if (c < 0.8) {
          const k = smoothstep(c / 0.8);
          headX = lerp(p1X, p2X, k);
          trainOpacity = cycle === 0 ? 1 : smoothstep(c / 0.35);
          activePairIdx = 2;
          turnPos = lerp(1, 2, k);
          testStrength = smoothstep((c - 0.55) / 0.25);
        } else if (c < 2.7) {
          headX = p2X;
          activePairIdx = 2;
          turnPos = 2;
          testStrength = 1;
        } else if (c < 3.7) {
          const k = smoothstep((c - 2.7) / 1.0);
          headX = lerp(p2X, p2X + 105, k);
          activePairIdx = 2;
          turnPos = 2;
          testStrength = 1 - smoothstep((c - 2.7) / 0.3);
        } else if (c < 7.4) {
          // Hold completed state (3.7 s) while tally is 0; gentle review sweep on S-trace
          headX = p2X + 105;
          activePairIdx = -1;
          const reviewT = (c - 3.7) / 3.7;
          turnPos = reviewT < 0.33 ? 0 : reviewT < 0.66 ? 1 : 2;
          testStrength = 0;
        } else {
          const k = smoothstep((c - 7.4) / 1.0);
          headX = lerp(p2X + 105, p2X + 225, k);
          trainOpacity = 1 - smoothstep((c - 7.4) / 0.65);
          activePairIdx = -1;
          turnPos = 2;
          testStrength = 0;
        }

        // Once the last pair has passed the ruler (u >= 3.2), keep tally at calculated value
        showTally = u >= 3.2;
        if (u >= 3.2 && u < 4.2) {
          const ct = u - 3.2;
          crankAngle = Math.sin(ct * Math.PI * 3) * Math.exp(-ct * 4) * 14;
        } else if (showTally) {
          crankAngle = Math.sin(t * 1.4) * 1.2;
        }
      } else {
        // Step 3 (Remember): all four bars feed across the ruler again in a 9.6 s loop
        const DUR = 9.6;
        const cycle = Math.floor(u / DUR);
        const c = u - cycle * DUR;

        if (c < 0.9) {
          const k = smoothstep(c / 0.9);
          headX = lerp(860, p0X, k);
          trainOpacity = cycle === 0 ? 1 : smoothstep(c / 0.4);
          activePairIdx = 0;
          turnPos = 0;
          testStrength = smoothstep((c - 0.65) / 0.25);
        } else if (c < 2.4) {
          headX = p0X;
          activePairIdx = 0;
          turnPos = 0;
          testStrength = 1;
        } else if (c < 3.1) {
          const k = smoothstep((c - 2.4) / 0.7);
          headX = lerp(p0X, p1X, k);
          activePairIdx = k < 0.5 ? 0 : 1;
          turnPos = k;
          testStrength = 0;
        } else if (c < 4.6) {
          headX = p1X;
          activePairIdx = 1;
          turnPos = 1;
          testStrength = 1;
        } else if (c < 5.3) {
          const k = smoothstep((c - 4.6) / 0.7);
          headX = lerp(p1X, p2X, k);
          activePairIdx = k < 0.5 ? 1 : 2;
          turnPos = 1 + k;
          testStrength = 0;
        } else if (c < 6.8) {
          headX = p2X;
          activePairIdx = 2;
          turnPos = 2;
          testStrength = 1;
        } else if (c < 9.0) {
          // Roll clear and hold finished state (>= 2.5 s combined with pair 2 test)
          const k = smoothstep((c - 6.8) / 0.8);
          headX = lerp(p2X, p2X + 180, k);
          activePairIdx = -1;
          turnPos = 2;
          testStrength = 0;
        } else {
          const k = smoothstep((c - 9.0) / 0.6);
          headX = lerp(p2X + 180, p2X + 290, k);
          trainOpacity = 1 - k;
          activePairIdx = -1;
          turnPos = 2;
          testStrength = 0;
        }

        showTally = true;
        crankAngle = Math.sin(t * 1.4) * 1.2;
      }

      // 1. Position wagons, rotate wheels, and highlight the undersized bar in the active pair
      const activePair = activePairIdx >= 0 ? pairs[activePairIdx] : null;
      const wagons = state.wagons;
      let liftLeft = 0;
      let liftRight = 0;

      state.els.wagonsG.setAttribute('opacity', trainOpacity.toFixed(3));

      for (let i = 0; i < wagons.length; i++) {
        const w = wagons[i];
        const wx = headX - i * WAGON_DX;
        w.g.setAttribute('transform', 'translate(' + wx.toFixed(1) + ' 0)');

        const rotDeg = ((wx / WHEEL_R) * (180 / Math.PI)) % 360;
        for (let j = 0; j < w.wheels.length; j++) {
          const wh = w.wheels[j];
          wh.g.setAttribute(
            'transform',
            'translate(' + wh.cx + ' 656) rotate(' + rotDeg.toFixed(1) + ')'
          );
        }

        // Physical shoe lift: exact height above threshold (2), plus 3 px contact seating for height == 2
        const barLift =
          w.mag > THRESH
            ? (w.mag - THRESH) * PX_PER_UNIT
            : w.mag === THRESH
              ? 3
              : 0;

        if (barLift > 0 && trainOpacity > 0.05) {
          const dL = Math.abs(wx - SHOE_LEFT_X);
          if (dL < 70) {
            const ovL = 1 - smoothstep((dL - 44) / 26);
            liftLeft = Math.max(liftLeft, barLift * ovL * trainOpacity);
          }
          const dR = Math.abs(wx - SHOE_RIGHT_X);
          if (dR < 70) {
            const ovR = 1 - smoothstep((dR - 44) / 26);
            liftRight = Math.max(liftRight, barLift * ovR * trainOpacity);
          }
        }

        // Highlight orange ONLY on the undersized neighbour in the currently tested pair
        const isShortActive =
          activePair &&
          testStrength > 0.25 &&
          ((i === activePair.leftStep && !activePair.leftOk) ||
            (i === activePair.rightStep && !activePair.rightOk));

        const isTallActive =
          activePair &&
          testStrength > 0.25 &&
          ((i === activePair.leftStep && activePair.leftOk) ||
            (i === activePair.rightStep && activePair.rightOk));

        if (isShortActive) {
          w.barRect.setAttribute('fill', 'var(--sk-accent-soft)');
          w.barRect.setAttribute('stroke', 'var(--sk-accent)');
        } else if (isTallActive) {
          w.barRect.setAttribute('fill', 'var(--sk-pale-strong)');
          w.barRect.setAttribute('stroke', 'var(--sk-navy)');
        } else {
          w.barRect.setAttribute('fill', 'var(--sk-pale)');
          w.barRect.setAttribute('stroke', 'var(--sk-navy)');
        }
      }

      // 2. Coupling yoke tracks the active pair's midpoint
      if (activePair) {
        const xRightWagon = headX - activePair.rightStep * WAGON_DX;
        const xLeftWagon = headX - activePair.leftStep * WAGON_DX;
        const yokeX = (xLeftWagon + xRightWagon) * 0.5;
        state.els.pairYoke.setAttribute(
          'transform',
          'translate(' + yokeX.toFixed(1) + ' 650)'
        );
        state.els.pairYoke.setAttribute('opacity', trainOpacity.toFixed(3));
      } else {
        state.els.pairYoke.setAttribute('opacity', '0');
      }

      // 3. Barrier shoes, balanced AND-latch rocker, release pin, and gate arm
      state.els.beamLeft.setAttribute(
        'transform',
        'translate(0 ' + (-liftLeft).toFixed(1) + ')'
      );
      state.els.beamRight.setAttribute(
        'transform',
        'translate(0 ' + (-liftRight).toFixed(1) + ')'
      );

      const yL = 494 - liftLeft;
      const yR = 494 - liftRight;
      const rockerY = (yL + yR) * 0.5;
      const rockerAngle =
        Math.atan2(yR - yL, SHOE_RIGHT_X - SHOE_LEFT_X) * (180 / Math.PI);

      state.els.rocker.setAttribute(
        'transform',
        'translate(' +
          BARRIER_CENTER_X +
          ' ' +
          rockerY.toFixed(1) +
          ') rotate(' +
          rockerAngle.toFixed(2) +
          ')'
      );

      // Center release pin only lifts if BOTH shoes meet or exceed threshold
      const bothLift = Math.min(liftLeft, liftRight);
      const oneSidePressure = Math.max(liftLeft, liftRight) > 10 && bothLift === 0;
      const pinTremor = oneSidePressure ? Math.sin(t * 18) * 0.8 : 0;
      const pinLift = bothLift > 0 ? bothLift : Math.max(0, pinTremor);

      state.els.releasePin.setAttribute(
        'transform',
        'translate(0 ' + (-pinLift).toFixed(2) + ')'
      );

      // Gate stays closed (0 deg) when no pair qualifies; tiny mechanical shudder under one-sided load
      const gateRattle = oneSidePressure ? Math.sin(t * 14) * 0.65 : 0;
      const gateAngle = bothLift > 0 ? -Math.min(42, bothLift * 1.4) : gateRattle;
      state.els.gateArm.setAttribute(
        'transform',
        'translate(1296 556) rotate(' + gateAngle.toFixed(2) + ')'
      );

      // 4. Orange shortfall gap indicator under the short bar
      if (activePair && testStrength > 0.1 && (!activePair.leftOk || !activePair.rightOk)) {
        const gapX = !activePair.leftOk ? SHOE_LEFT_X : SHOE_RIGHT_X;
        const pulse = 0.78 + 0.22 * Math.sin(t * 5.2);
        state.els.gapIndicator.setAttribute(
          'transform',
          'translate(' + gapX + ' 0)'
        );
        state.els.gapIndicator.setAttribute(
          'opacity',
          (testStrength * pulse * trainOpacity).toFixed(3)
        );
      } else {
        state.els.gapIndicator.setAttribute('opacity', '0');
      }

      // 5. Update S-trace turn marker and highlight the two steps at the tested turn
      const idx0 = clamp(Math.floor(turnPos), 0, lastPairIdx);
      const idx1 = clamp(Math.ceil(turnPos), 0, lastPairIdx);
      const frac = turnPos - idx0;
      const sIdx0 = pairs[idx0].turnSampleIndex;
      const sIdx1 = pairs[idx1].turnSampleIndex;
      const mx = lerp(xS(sIdx0), xS(sIdx1), frac);
      const my = lerp(yS(state.S[sIdx0]), yS(state.S[sIdx1]), frac);
      const markerScale = 1 + 0.05 * Math.sin(t * 3.6);

      state.els.turnMarker.setAttribute(
        'transform',
        'translate(' +
          mx.toFixed(1) +
          ' ' +
          my.toFixed(1) +
          ') scale(' +
          markerScale.toFixed(3) +
          ')'
      );

      const focusPair = pairs[clamp(Math.round(turnPos), 0, lastPairIdx)];
      for (let i = 0; i < state.sSegments.length; i++) {
        const seg = state.sSegments[i];
        const isInPair =
          i === focusPair.rightStep || i === focusPair.leftStep;
        if (isInPair && state.mags[i] < THRESH) {
          seg.setAttribute('stroke', 'var(--sk-accent)');
          seg.setAttribute('stroke-width', '5');
        } else if (isInPair) {
          seg.setAttribute('stroke', 'var(--sk-navy)');
          seg.setAttribute('stroke-width', '5');
        } else {
          seg.setAttribute('stroke', 'var(--sk-blue-line)');
          seg.setAttribute('stroke-width', '3.5');
        }
      }

      for (let i = 0; i < state.sDots.length; i++) {
        const dot = state.sDots[i];
        if (i === focusPair.turnSampleIndex) {
          dot.setAttribute('fill', 'var(--sk-accent)');
          dot.setAttribute('stroke', 'var(--sk-navy)');
        } else {
          dot.setAttribute('fill', 'var(--sk-card)');
          dot.setAttribute('stroke', 'var(--sk-navy)');
        }
      }

      // 6. Tally display and mechanical side crank
      const nextTally = showTally ? String(state.qualifyingCount) : '–';
      if (state.lastTally !== nextTally) {
        state.els.tallyText.textContent = nextTally;
        state.lastTally = nextTally;
      }

      state.els.tallyCrank.setAttribute(
        'transform',
        'translate(1776 550) rotate(' + crankAngle.toFixed(2) + ')'
      );
    },

    dispose() {
      state = null;
    }
  };
})());

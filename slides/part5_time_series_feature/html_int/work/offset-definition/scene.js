Scene.register('offset-definition', (() => {
  const NS = 'http://www.w3.org/2000/svg';
  const PLOT_X0 = 244;
  const PLOT_X1 = 1036;
  const PAD_L = 56;
  const PAD_R = 50;
  const Y_ZERO = 638;
  const SCALE_Y = 39;
  const Y_TICKS = [-2, 0, 2, 4, 6];
  const MINOR_TICKS = [-1, 1, 3, 5];

  let els = {};
  let raw = [];
  let N = 0;
  let mean = 0;
  let centred = [];
  let runningMeans = [];
  let dx = 98;
  let currentStep = 1;
  let hasCompletedDrain = false;
  let lastStep = -1;

  let activeStems = [];
  let activeDots = [];
  let activePins = [];
  let incomingStems = [];
  let incomingDots = [];
  let incomingPins = [];
  let ghostLines = [];
  let ghostRings = [];
  let hangerLines = [];
  let hangerHeads = [];
  let pulseTicks = [];
  let flowDashes = [];
  let bubbles = [];

  function el(tag, attrs, parent) {
    const node = document.createElementNS(NS, tag);
    if (attrs) {
      for (const k in attrs) node.setAttribute(k, String(attrs[k]));
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function q(api, id) {
    return api.slide.querySelector('#offset-definition-' + id);
  }

  function xOf(i) {
    return PLOT_X0 + PAD_L + i * dx;
  }

  function yOf(v) {
    return Y_ZERO - v * SCALE_Y;
  }

  function clamp(x, a, b) {
    return x < a ? a : x > b ? b : x;
  }

  function easeOutCubic(x) {
    const u = 1 - clamp(x, 0, 1);
    return 1 - u * u * u;
  }

  function easeInOutCubic(x) {
    const u = clamp(x, 0, 1);
    return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
  }

  function fmt(v) {
    const r = Math.round(v * 100) / 100;
    return Number.isInteger(r) ? String(r) : r.toFixed(1);
  }

  function fmtSigned(v) {
    const r = Math.round(v * 100) / 100;
    if (r === 0) return '0';
    return (r > 0 ? '+' : '\u2212') + fmt(Math.abs(r));
  }

  function fmtMinus(v) {
    if (v < 0) return '\u2212' + fmt(Math.abs(v));
    return fmt(v);
  }

  function clearNode(node) {
    if (!node) return;
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function waveOffset(x, amp, t) {
    return (
      Math.sin(t * 2.0 + x * 0.0155) * amp +
      Math.cos(t * 1.15 - x * 0.024) * (amp * 0.42)
    );
  }

  function updateWater(level, t, drainRate, refillRate) {
    const levelY = yOf(level);
    const amp = 0.7 + clamp(level / 4, 0, 1) * 1.9 + drainRate * 1.4 + refillRate * 1.2;

    const xStart = 246;
    const xEnd = 1034;
    const stepX = 24;
    let topPts = '';
    let ribBot = [];
    let firstY = 0;
    let lastY = 0;

    for (let x = xStart; x <= xEnd; x += stepX) {
      const xx = x > xEnd ? xEnd : x;
      const yy = Math.min(Y_ZERO, levelY + waveOffset(xx, amp, t));
      const sy = yy.toFixed(1);
      if (xx === xStart) {
        firstY = yy;
        topPts = 'M ' + xx + ' ' + sy;
      } else {
        topPts += ' L ' + xx + ' ' + sy;
      }
      ribBot.push([xx, Math.min(Y_ZERO, yy + 10)]);
      lastY = yy;
    }
    if ((xEnd - xStart) % stepX !== 0) {
      const yy = Math.min(Y_ZERO, levelY + waveOffset(xEnd, amp, t));
      topPts += ' L ' + xEnd + ' ' + yy.toFixed(1);
      ribBot.push([xEnd, Math.min(Y_ZERO, yy + 10)]);
      lastY = yy;
    }

    if (els.waterFill) {
      const fillD =
        level > 0.01
          ? topPts + ' L ' + xEnd + ' ' + Y_ZERO + ' L ' + xStart + ' ' + Y_ZERO + ' Z'
          : '';
      els.waterFill.setAttribute('d', fillD);
    }

    if (els.waterRibbon) {
      if (level > 0.14) {
        let rd = topPts;
        for (let k = ribBot.length - 1; k >= 0; k--) {
          rd += ' L ' + ribBot[k][0] + ' ' + ribBot[k][1].toFixed(1);
        }
        rd += ' Z';
        els.waterRibbon.setAttribute('d', rd);
        els.waterRibbon.setAttribute('opacity', String(clamp((level - 0.14) / 0.5, 0, 1)));
      } else {
        els.waterRibbon.setAttribute('opacity', '0');
      }
    }

    if (els.waterSurface) {
      const surfPts = level > 0.02 ? topPts : '';
      if (level > 0.02) {
        els.waterSurface.setAttribute('d', surfPts);
      } else {
        let flat = '';
        for (let x = xStart; x <= xEnd; x += 32) {
          const yy = Y_ZERO - 0.3 + Math.sin(t * 2.0 + x * 0.02) * 0.6;
          flat += (x === xStart ? 'M ' : ' L ') + x + ' ' + yy.toFixed(1);
        }
        flat += ' L ' + xEnd + ' ' + (Y_ZERO - 0.3).toFixed(1);
        els.waterSurface.setAttribute('d', flat);
      }
    }

    const h = Y_ZERO - levelY;
    const flowOp = clamp((level - 0.65) / 1.2, 0, 0.85);
    for (let i = 0; i < flowDashes.length; i++) {
      const f = flowDashes[i];
      const frac = [0.34, 0.60, 0.82][i];
      const speed = 18 + drainRate * 120 - refillRate * 55;
      const offset = ((t * speed + i * 270) % 860) - 80;
      const xx = 250 + offset;
      const yy = levelY + h * frac;
      f.setAttribute('x1', xx.toFixed(1));
      f.setAttribute('x2', (xx + 52 + drainRate * 28).toFixed(1));
      f.setAttribute('y1', yy.toFixed(1));
      f.setAttribute('y2', yy.toFixed(1));
      f.setAttribute('opacity', flowOp.toFixed(2));
    }

    const bubOp = refillRate > 0.04 && level > 0.35 ? clamp(refillRate * 1.4, 0, 0.9) : 0;
    for (let i = 0; i < bubbles.length; i++) {
      const b = bubbles[i];
      if (bubOp > 0.01) {
        const bx = 310 + i * 126 + Math.sin(t * 3.1 + i * 2.0) * 14;
        const cycle = (t * (0.9 + (i % 3) * 0.22) + i * 0.31) % 1;
        const by = Y_ZERO - 10 - cycle * Math.max(0, h - 20);
        b.setAttribute('cx', bx.toFixed(1));
        b.setAttribute('cy', by.toFixed(1));
        b.setAttribute('opacity', bubOp.toFixed(2));
      } else {
        b.setAttribute('opacity', '0');
      }
    }
  }

  function updateValveAndStream(valveOpenFrac, drainRate, trayLevel, t) {
    if (els.valveLever) {
      const angle = -90 + valveOpenFrac * 90;
      els.valveLever.setAttribute(
        'transform',
        'translate(1082 600) rotate(' + angle.toFixed(1) + ')'
      );
    }

    const trayH = clamp(trayLevel, 0, 1) * 18;
    const trayTop = 734 - trayH;
    if (els.trayWater) {
      els.trayWater.setAttribute('y', trayTop.toFixed(1));
      els.trayWater.setAttribute('height', trayH.toFixed(1));
    }
    if (els.trayWave) {
      if (trayH > 2) {
        let wd = '';
        for (let x = 1090; x <= 1150; x += 12) {
          const wy = trayTop + Math.sin(t * 4.5 + x * 0.14) * (0.8 + drainRate * 1.4);
          wd += (x === 1090 ? 'M ' : ' L ') + x + ' ' + wy.toFixed(1);
        }
        els.trayWave.setAttribute('d', wd);
        els.trayWave.setAttribute('opacity', '1');
      } else {
        els.trayWave.setAttribute('opacity', '0');
      }
    }

    if (els.drainStream) {
      if (drainRate > 0.03) {
        const hw = 2.5 + drainRate * 5.2;
        const sway = Math.sin(t * 14) * 1.0 * drainRate;
        const d =
          'M ' + (1120 - hw).toFixed(1) + ' 674 ' +
          'L ' + (1120 + hw).toFixed(1) + ' 674 ' +
          'L ' + (1120 + hw * 0.72 + sway).toFixed(1) + ' ' + trayTop.toFixed(1) + ' ' +
          'L ' + (1120 - hw * 0.72 + sway).toFixed(1) + ' ' + trayTop.toFixed(1) + ' Z';
        els.drainStream.setAttribute('d', d);
        els.drainStream.setAttribute('opacity', clamp(drainRate * 2.2, 0, 1).toFixed(2));
      } else {
        els.drainStream.setAttribute('opacity', '0');
      }
    }
  }

  function applyStemColors(highlightFirstOrange) {
    for (let i = 0; i < N; i++) {
      const isFirst = i === 0 && highlightFirstOrange;
      activeStems[i].setAttribute('stroke', isFirst ? 'var(--sk-accent)' : 'var(--sk-blue-band)');
      activeStems[i].setAttribute('stroke-width', isFirst ? '5.5' : '4.5');
      activeDots[i].setAttribute('fill', isFirst ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
      activePins[i].setAttribute('fill', 'var(--sk-card)');
    }
  }

  function updateFirstAnnot(curY0, topOp, diffOp, botOp, groupOp, bracketFrac) {
    if (!els.firstAnnotGroup) return;
    els.firstAnnotGroup.setAttribute('opacity', groupOp.toFixed(2));
    if (groupOp <= 0.01 || N === 0) return;

    const yStart = yOf(raw[0]);
    const yEnd = yOf(centred[0]);
    const yTip = yStart + (yEnd - yStart) * clamp(bracketFrac, 0, 1);

    els.annotBracket.setAttribute('y1', yStart.toFixed(1));
    els.annotBracket.setAttribute('y2', yTip.toFixed(1));

    if (bracketFrac > 0.12) {
      const headOp = clamp((bracketFrac - 0.12) / 0.15, 0, 1);
      els.annotHead.setAttribute(
        'points',
        '318,' + yTip.toFixed(1) + ' 310,' + (yTip - 13).toFixed(1) + ' 326,' + (yTip - 13).toFixed(1)
      );
      els.annotHead.setAttribute('opacity', headOp.toFixed(2));
    } else {
      els.annotHead.setAttribute('opacity', '0');
    }

    els.annotTop.setAttribute('opacity', topOp.toFixed(2));
    els.annotDiff.setAttribute('opacity', diffOp.toFixed(2));
    els.annotBot.setAttribute('opacity', botOp.toFixed(2));
  }

  function updateReadouts(showAfter, isOrange) {
    if (N === 0) {
      els.readoutBefore.textContent = '\u2013';
      els.readoutAfter.textContent = '\u2013';
      els.readoutDiffGroup.setAttribute('opacity', '0');
      return;
    }

    els.readoutBefore.textContent = fmtMinus(raw[0]);
    els.readoutDotTop.setAttribute('fill', isOrange ? 'var(--sk-accent)' : 'var(--sk-blue-mid)');
    els.readoutDotTop.setAttribute('stroke', 'var(--sk-navy)');

    if (showAfter) {
      els.readoutAfter.textContent = fmtMinus(centred[0]) + ' m/s\u00b2';
      els.readoutDotBot.setAttribute('fill', 'var(--sk-accent)');
      els.readoutDotBot.setAttribute('stroke', 'var(--sk-navy)');
      els.readoutArrow.setAttribute('opacity', '1');
      els.readoutArrowHead.setAttribute('opacity', '1');
      els.readoutDiffGroup.setAttribute('opacity', '1');
      els.readoutDiffText.textContent = fmtSigned(-mean);
    } else {
      els.readoutAfter.textContent = '\u2013';
      els.readoutDotBot.setAttribute('fill', 'var(--sk-card)');
      els.readoutDotBot.setAttribute('stroke', 'var(--sk-pale-border)');
      els.readoutArrow.setAttribute('opacity', '0');
      els.readoutArrowHead.setAttribute('opacity', '0');
      els.readoutDiffGroup.setAttribute('opacity', '0');
    }
  }

  return {
    setup(api) {
      els = {
        gridLines: q(api, 'grid-lines'),
        waterFill: q(api, 'water-fill'),
        waterRibbon: q(api, 'water-ribbon'),
        waterFlow: q(api, 'water-flow'),
        refillBubbles: q(api, 'refill-bubbles'),
        waterSurface: q(api, 'water-surface'),
        meanLine: q(api, 'mean-line'),
        meanBadge: q(api, 'mean-badge'),
        meanLabel: q(api, 'mean-label'),
        ticksY: q(api, 'axis-ticks-y'),
        ticksX: q(api, 'axis-ticks-x'),
        ghostGroup: q(api, 'ghost-group'),
        hangerGroup: q(api, 'hanger-group'),
        activeGroup: q(api, 'active-group'),
        incomingGroup: q(api, 'incoming-group'),
        tickPulseGroup: q(api, 'tick-pulse-group'),
        firstAnnotGroup: q(api, 'first-annot-group'),
        annotTickTop: q(api, 'annot-tick-top'),
        annotBracket: q(api, 'annot-bracket'),
        annotHead: q(api, 'annot-head'),
        annotTop: q(api, 'annot-top'),
        annotTopText: q(api, 'annot-top-text'),
        annotDiff: q(api, 'annot-diff'),
        annotDiffText: q(api, 'annot-diff-text'),
        annotBot: q(api, 'annot-bot'),
        annotBotText: q(api, 'annot-bot-text'),
        valveLever: q(api, 'valve-lever'),
        drainStream: q(api, 'drain-stream'),
        trayWater: q(api, 'tray-water'),
        trayWave: q(api, 'tray-wave'),
        readoutDotTop: q(api, 'readout-dot-top'),
        readoutArrow: q(api, 'readout-arrow'),
        readoutArrowHead: q(api, 'readout-arrow-head'),
        readoutDotBot: q(api, 'readout-dot-bot'),
        readoutBefore: q(api, 'readout-before'),
        readoutAfter: q(api, 'readout-after'),
        readoutDiffGroup: q(api, 'readout-diff-group'),
        readoutDiffText: q(api, 'readout-diff-text'),
      };

      clearNode(els.gridLines);
      clearNode(els.ticksY);
      clearNode(els.ticksX);
      clearNode(els.waterFlow);
      clearNode(els.refillBubbles);
      clearNode(els.ghostGroup);
      clearNode(els.hangerGroup);
      clearNode(els.activeGroup);
      clearNode(els.incomingGroup);
      clearNode(els.tickPulseGroup);

      activeStems = [];
      activeDots = [];
      activePins = [];
      incomingStems = [];
      incomingDots = [];
      incomingPins = [];
      ghostLines = [];
      ghostRings = [];
      hangerLines = [];
      hangerHeads = [];
      pulseTicks = [];
      flowDashes = [];
      bubbles = [];

      raw =
        typeof Signals !== 'undefined' && Array.isArray(Signals.Doffset)
          ? Signals.Doffset.slice()
          : [];
      N = raw.length;
      mean = N > 0 ? raw.reduce((a, b) => a + b, 0) / N : 0;
      centred = raw.map((v) => v - mean);
      runningMeans = [];
      let sum = 0;
      for (let i = 0; i < N; i++) {
        sum += raw[i];
        runningMeans.push(sum / (i + 1));
      }
      dx = N > 1 ? (PLOT_X1 - PLOT_X0 - PAD_L - PAD_R) / (N - 1) : 98;
      currentStep = 1;
      hasCompletedDrain = false;
      lastStep = -1;

      for (let k = 0; k < Y_TICKS.length; k++) {
        const v = Y_TICKS[k];
        const yy = yOf(v);
        if (v !== 0) {
          el('line', {
            x1: PLOT_X0 + 2,
            y1: yy,
            x2: PLOT_X1 - 2,
            y2: yy,
            stroke: 'var(--sk-pale)',
            'stroke-width': 2.5,
          }, els.gridLines);
        }
        el('line', {
          x1: 244,
          y1: yy,
          x2: 256,
          y2: yy,
          stroke: 'var(--sk-navy)',
          'stroke-width': 2.5,
        }, els.ticksY);
        if (v !== 0) {
          el('line', {
            x1: 222,
            y1: yy,
            x2: 230,
            y2: yy,
            stroke: 'var(--sk-navy)',
            'stroke-width': 3,
            'stroke-linecap': 'round',
          }, els.ticksY);
        }
        const label = el('text', {
          x: 208,
          y: yy + 14,
          'font-family': 'inherit',
          'font-size': 40,
          'font-weight': 650,
          fill: 'var(--sk-navy)',
          'text-anchor': 'end',
        }, els.ticksY);
        label.textContent = fmtMinus(v);
      }

      for (let k = 0; k < MINOR_TICKS.length; k++) {
        const yy = yOf(MINOR_TICKS[k]);
        el('line', {
          x1: 244,
          y1: yy,
          x2: 252,
          y2: yy,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 2,
        }, els.ticksY);
      }

      for (let i = 0; i < 3; i++) {
        flowDashes.push(el('line', {
          x1: 260,
          y1: 560,
          x2: 312,
          y2: 560,
          stroke: 'var(--sk-pale)',
          'stroke-width': 4,
          'stroke-linecap': 'round',
          opacity: 0,
        }, els.waterFlow));
      }

      for (let i = 0; i < 6; i++) {
        bubbles.push(el('circle', {
          cx: 310 + i * 126,
          cy: 600,
          r: 4 + (i % 2) * 2,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-blue-line)',
          'stroke-width': 2,
          opacity: 0,
        }, els.refillBubbles));
      }

      if (N > 0) {
        if (els.meanLine) {
          const my = yOf(mean);
          els.meanLine.setAttribute('y1', my);
          els.meanLine.setAttribute('y2', my);
        }
        if (els.meanLabel) {
          els.meanLabel.textContent = 'Mean ' + fmtSigned(mean);
        }
        if (els.annotTickTop) {
          const y0Top = yOf(raw[0]);
          els.annotTickTop.setAttribute('y1', y0Top);
          els.annotTickTop.setAttribute('y2', y0Top);
        }
        if (els.annotTopText) els.annotTopText.textContent = fmtMinus(raw[0]);
        if (els.annotDiffText) els.annotDiffText.textContent = fmtSigned(-mean);
        if (els.annotBotText) els.annotBotText.textContent = fmtMinus(centred[0]);
      } else if (els.meanLabel) {
        els.meanLabel.textContent = 'Mean \u2013';
      }

      for (let i = 0; i < N; i++) {
        const xx = xOf(i);
        const yOrig = yOf(raw[i]);

        const tx = el('text', {
          x: xx,
          y: 789,
          'font-family': 'inherit',
          'font-size': 40,
          'font-weight': 650,
          fill: 'var(--sk-navy)',
          'text-anchor': 'middle',
        }, els.ticksX);
        tx.textContent = String(i + 1);

        ghostLines.push(el('line', {
          x1: xx,
          y1: Y_ZERO,
          x2: xx,
          y2: yOrig,
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 3,
          'stroke-dasharray': '7 6',
        }, els.ghostGroup));

        ghostRings.push(el('circle', {
          cx: xx,
          cy: yOrig,
          r: 8,
          fill: 'var(--sk-card)',
          stroke: 'var(--sk-pale-border)',
          'stroke-width': 2.5,
        }, els.ghostGroup));

        hangerLines.push(el('line', {
          x1: xx + 16,
          y1: yOrig,
          x2: xx + 16,
          y2: yOrig,
          stroke: 'var(--sk-blue-mid)',
          'stroke-width': 3,
          'stroke-linecap': 'round',
        }, els.hangerGroup));

        hangerHeads.push(el('polygon', {
          points: (xx + 16) + ',' + yOrig + ' ' + (xx + 10) + ',' + (yOrig - 10) + ' ' + (xx + 22) + ',' + (yOrig - 10),
          fill: 'var(--sk-blue-mid)',
          opacity: 0,
        }, els.hangerGroup));

        activeStems.push(el('line', {
          x1: xx,
          y1: Y_ZERO,
          x2: xx,
          y2: Y_ZERO,
          stroke: 'var(--sk-blue-band)',
          'stroke-width': 4.5,
          'stroke-linecap': 'round',
        }, els.activeGroup));

        activeDots.push(el('circle', {
          cx: xx,
          cy: Y_ZERO,
          r: 10,
          fill: 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
        }, els.activeGroup));

        activePins.push(el('circle', {
          cx: xx,
          cy: Y_ZERO,
          r: 3,
          fill: 'var(--sk-card)',
        }, els.activeGroup));

        incomingStems.push(el('line', {
          x1: xx,
          y1: Y_ZERO,
          x2: xx,
          y2: yOrig,
          stroke: i === 0 ? 'var(--sk-accent)' : 'var(--sk-blue-band)',
          'stroke-width': i === 0 ? 5.5 : 4.5,
          'stroke-linecap': 'round',
        }, els.incomingGroup));

        incomingDots.push(el('circle', {
          cx: xx,
          cy: yOrig,
          r: 10,
          fill: i === 0 ? 'var(--sk-accent)' : 'var(--sk-blue-mid)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 3,
        }, els.incomingGroup));

        incomingPins.push(el('circle', {
          cx: xx,
          cy: yOrig,
          r: 3,
          fill: 'var(--sk-card)',
        }, els.incomingGroup));

        pulseTicks.push(el('rect', {
          x: xx - 11,
          y: yOrig - 4,
          width: 22,
          height: 8,
          rx: 4,
          fill: 'var(--sk-accent)',
          stroke: 'var(--sk-navy)',
          'stroke-width': 2,
          opacity: 0,
        }, els.tickPulseGroup));
      }

      updateWater(0, 0, 0, 0);
      updateReadouts(false, false);
    },

    step(n, api) {
      currentStep = Math.max(1, n || 1);
      if (currentStep === 1) {
        hasCompletedDrain = false;
      }
      lastStep = -1;
    },

    draw(api, t, dt) {
      const u = Math.max(0, t - (api.stepStarted || 0));

      if (N === 0) {
        updateWater(0, t, 0, 0);
        updateValveAndStream(0, 0, 0, t);
        updateReadouts(false, false);
        return;
      }

      if (currentStep !== lastStep) {
        lastStep = currentStep;
        applyStemColors(currentStep >= 2);
      }

      if (currentStep === 1) {
        els.activeGroup.setAttribute('transform', 'translate(0 0)');
        els.incomingGroup.setAttribute('opacity', '0');
        els.ghostGroup.setAttribute('opacity', '0');
        els.firstAnnotGroup.setAttribute('opacity', '0');

        let latestArrived = 0;
        let running = runningMeans[0];
        let totalWeight = 0;
        let weightedSum = 0;

        for (let i = 0; i < N; i++) {
          const startAt = i * 0.22;
          const grow = i === 0 ? clamp(0.5 + u / 0.22, 0, 1) : easeOutCubic((u - startAt) / 0.24);
          const vCur = raw[i] * grow;
          const yCur = yOf(vCur);
          activeStems[i].setAttribute('y2', yCur.toFixed(1));
          activeDots[i].setAttribute('cy', yCur.toFixed(1));
          activePins[i].setAttribute('cy', yCur.toFixed(1));
          const vis = grow > 0.02 ? '1' : '0';
          activeStems[i].setAttribute('opacity', vis);
          activeDots[i].setAttribute('opacity', vis);
          activePins[i].setAttribute('opacity', vis);

          const w = easeOutCubic((u - startAt - 0.14) / 0.45);
          if (w > 0) {
            totalWeight += w;
            weightedSum += raw[i] * w;
            latestArrived = i;
          }
        }

        running = totalWeight > 0.01 ? weightedSum / totalWeight : raw[0];
        const levelY = yOf(running);
        const settledOp = easeOutCubic((u - 1.95) / 0.55);

        els.meanLine.setAttribute('opacity', (settledOp * 0.95).toFixed(2));
        els.meanBadge.setAttribute('opacity', settledOp.toFixed(2));

        const cycleAfter = u > 2.6 ? (u - 2.6) % 3.6 : -1;
        for (let i = 0; i < N; i++) {
          const tLaunch = i * 0.22 + 0.2;
          const localP = (u - tLaunch) / 0.46;
          let tickOp = 0;
          let tickFrac = 0;

          if (localP >= 0 && localP <= 1.25) {
            tickFrac = easeInOutCubic(Math.min(1, localP));
            tickOp = localP <= 0.9 ? 1 : clamp((1.25 - localP) / 0.35, 0, 1);
          } else if (cycleAfter >= 0) {
            const rp = (cycleAfter - i * 0.14) / 0.52;
            if (rp >= 0 && rp <= 1.15) {
              tickFrac = easeInOutCubic(Math.min(1, rp));
              tickOp = rp <= 0.85 ? 0.88 : clamp((1.15 - rp) / 0.3, 0, 0.88);
            }
          }

          if (tickOp > 0.01) {
            const yTip = yOf(raw[i]);
            const yTick = yTip + (levelY - yTip) * tickFrac;
            pulseTicks[i].setAttribute('y', (yTick - 4).toFixed(1));
            pulseTicks[i].setAttribute('opacity', tickOp.toFixed(2));
          } else {
            pulseTicks[i].setAttribute('opacity', '0');
          }

          hangerLines[i].setAttribute('x1', xOf(i));
          hangerLines[i].setAttribute('x2', xOf(i));
          hangerLines[i].setAttribute('y1', yOf(raw[i]).toFixed(1));
          hangerLines[i].setAttribute('y2', yOf(mean).toFixed(1));
          hangerLines[i].setAttribute('stroke', 'var(--sk-pale-border)');
          hangerLines[i].setAttribute('stroke-dasharray', '4 4');
          hangerHeads[i].setAttribute('opacity', '0');
        }
        els.hangerGroup.setAttribute('opacity', (settledOp * 0.7).toFixed(2));

        updateWater(running, t, 0, 0);
        updateValveAndStream(0, 0, 0, t);
        updateReadouts(false, false);
        return;
      }

      for (let i = 0; i < N; i++) {
        pulseTicks[i].setAttribute('opacity', '0');
      }

      if (currentStep === 2) {
        els.activeGroup.setAttribute('transform', 'translate(0 0)');
        els.incomingGroup.setAttribute('opacity', '0');
        els.hangerGroup.setAttribute('opacity', '0');
        els.meanLine.setAttribute('opacity', '0.95');
        els.meanBadge.setAttribute('opacity', '1');

        const CYC = 9.0;
        const p = u % CYC;
        let level = mean;
        let valveOpen = 0;
        let drainRate = 0;
        let refillRate = 0;
        let trayLevel = 0;

        if (p < 0.5) {
          valveOpen = easeInOutCubic(p / 0.5);
          trayLevel = 0;
        } else if (p < 3.0) {
          const dp = (p - 0.5) / 2.5;
          const e = easeInOutCubic(dp);
          level = mean * (1 - e);
          valveOpen = 1;
          drainRate = Math.sin(dp * Math.PI);
          trayLevel = e;
        } else if (p < 3.4) {
          level = 0;
          valveOpen = 1 - easeInOutCubic((p - 3.0) / 0.4);
          trayLevel = 1;
        } else if (p < 6.8) {
          level = 0;
          valveOpen = 0;
          trayLevel = 1;
        } else if (p < 8.6) {
          const rp = (p - 6.8) / 1.8;
          const e = easeInOutCubic(rp);
          level = mean * e;
          refillRate = Math.sin(rp * Math.PI);
          trayLevel = 1 - e;
        } else {
          level = mean;
          valveOpen = 0;
          trayLevel = 0;
        }

        if (u >= 3.0) hasCompletedDrain = true;

        const dropFrac = clamp((mean - level) / (mean || 1), 0, 1);
        const shift = mean - level;

        for (let i = 0; i < N; i++) {
          const yCur = yOf(raw[i] - shift);
          activeStems[i].setAttribute('y2', yCur.toFixed(1));
          activeDots[i].setAttribute('cy', yCur.toFixed(1));
          activePins[i].setAttribute('cy', yCur.toFixed(1));
          activeStems[i].setAttribute('opacity', '1');
          activeDots[i].setAttribute('opacity', '1');
          activePins[i].setAttribute('opacity', '1');
        }

        const ghostOp = p < 7.0 ? clamp(dropFrac * 2.5 + (p < 0.5 ? p / 0.5 : 0), 0, 0.95) : clamp((8.4 - p) / 1.4, 0, 0.95);
        els.ghostGroup.setAttribute('opacity', ghostOp.toFixed(2));

        const groupOp = p < 6.9 ? clamp(p / 0.35, 0, 1) : clamp((8.2 - p) / 1.0, 0, 1);
        const topOp = p < 6.8 ? clamp((p - 0.1) / 0.35, 0, 1) : clamp((8.1 - p) / 0.9, 0, 1);
        const diffOp = p < 6.8 ? clamp((dropFrac - 0.42) / 0.2, 0, 1) : clamp((7.9 - p) / 0.8, 0, 1);
        const botOp = p < 6.8 ? clamp((dropFrac - 0.9) / 0.1, 0, 1) : clamp((7.8 - p) / 0.7, 0, 1);
        updateFirstAnnot(yOf(raw[0] - shift), topOp, diffOp, botOp, groupOp, dropFrac);

        updateWater(level, t, drainRate, refillRate);
        updateValveAndStream(valveOpen, drainRate, trayLevel, t);
        updateReadouts(hasCompletedDrain, true);
        return;
      }

      const CYC3 = 9.2;
      const p3 = u % CYC3;
      const trainSpan = N * dx;
      let level3 = mean;
      let valve3 = 0;
      let drain3 = 0;
      let refill3 = 0;
      let tray3 = 0;
      let feeding = false;

      if (p3 < 1.55) {
        feeding = true;
        const fp = easeInOutCubic(p3 / 1.55);
        const sx = fp * trainSpan;
        els.activeGroup.setAttribute('transform', 'translate(' + (-sx).toFixed(1) + ' 0)');
        els.incomingGroup.setAttribute('transform', 'translate(' + (trainSpan - sx).toFixed(1) + ' 0)');
        els.incomingGroup.setAttribute('opacity', '1');
        level3 = mean;
        tray3 = 0;
      } else {
        els.activeGroup.setAttribute('transform', 'translate(0 0)');
        els.incomingGroup.setAttribute('opacity', '0');

        if (p3 < 2.0) {
          valve3 = easeInOutCubic((p3 - 1.55) / 0.45);
        } else if (p3 < 4.5) {
          const dp = (p3 - 2.0) / 2.5;
          const e = easeInOutCubic(dp);
          level3 = mean * (1 - e);
          valve3 = 1;
          drain3 = Math.sin(dp * Math.PI);
          tray3 = e;
        } else if (p3 < 4.9) {
          level3 = 0;
          valve3 = 1 - easeInOutCubic((p3 - 4.5) / 0.4);
          tray3 = 1;
        } else if (p3 < 7.9) {
          level3 = 0;
          tray3 = 1;
        } else {
          const rp = (p3 - 7.9) / 1.3;
          const e = easeInOutCubic(rp);
          level3 = mean * e;
          refill3 = Math.sin(rp * Math.PI);
          tray3 = 1 - e;
        }
      }

      if (u >= 4.5) hasCompletedDrain = true;

      els.meanLine.setAttribute('opacity', '0.95');
      els.meanBadge.setAttribute('opacity', '1');

      const drop3 = clamp((mean - level3) / (mean || 1), 0, 1);
      const shift3 = mean - level3;

      for (let i = 0; i < N; i++) {
        const yOrig = yOf(raw[i]);
        const yCur = yOf(raw[i] - shift3);
        activeStems[i].setAttribute('y2', yCur.toFixed(1));
        activeDots[i].setAttribute('cy', yCur.toFixed(1));
        activePins[i].setAttribute('cy', yCur.toFixed(1));
        activeStems[i].setAttribute('opacity', '1');
        activeDots[i].setAttribute('opacity', '1');
        activePins[i].setAttribute('opacity', '1');

        if (i >= 1) {
          const hx = xOf(i) + 16;
          hangerLines[i].setAttribute('x1', hx);
          hangerLines[i].setAttribute('x2', hx);
          hangerLines[i].setAttribute('y1', yOrig.toFixed(1));
          hangerLines[i].setAttribute('y2', yCur.toFixed(1));
          hangerLines[i].setAttribute('stroke', 'var(--sk-blue-mid)');
          hangerLines[i].setAttribute('stroke-dasharray', 'none');
          if (drop3 > 0.14) {
            hangerHeads[i].setAttribute(
              'points',
              hx + ',' + yCur.toFixed(1) + ' ' + (hx - 6) + ',' + (yCur - 10).toFixed(1) + ' ' + (hx + 6) + ',' + (yCur - 10).toFixed(1)
            );
            hangerHeads[i].setAttribute('opacity', clamp((drop3 - 0.14) / 0.15, 0, 1).toFixed(2));
          } else {
            hangerHeads[i].setAttribute('opacity', '0');
          }
        } else {
          hangerLines[i].setAttribute('opacity', '0');
          hangerHeads[i].setAttribute('opacity', '0');
        }
      }

      const ghost3Op = feeding ? 0 : p3 < 8.0 ? clamp((p3 - 1.55) / 0.4, 0, 0.95) : clamp((9.0 - p3) / 1.0, 0, 0.95);
      els.ghostGroup.setAttribute('opacity', ghost3Op.toFixed(2));

      const hanger3Op = feeding ? 0 : p3 < 7.9 ? clamp(drop3 * 2.2, 0, 0.9) : clamp((8.9 - p3) / 0.9, 0, 0.9);
      els.hangerGroup.setAttribute('opacity', hanger3Op.toFixed(2));
      for (let i = 1; i < N; i++) {
        hangerLines[i].setAttribute('opacity', '1');
      }

      const gOp3 = feeding ? 0 : p3 < 7.9 ? clamp((p3 - 1.55) / 0.35, 0, 1) : clamp((8.85 - p3) / 0.85, 0, 1);
      const tOp3 = feeding ? 0 : p3 < 7.9 ? clamp((p3 - 1.65) / 0.35, 0, 1) : clamp((8.8 - p3) / 0.8, 0, 1);
      const dOp3 = feeding ? 0 : p3 < 7.9 ? clamp((drop3 - 0.42) / 0.2, 0, 1) : clamp((8.65 - p3) / 0.7, 0, 1);
      const bOp3 = feeding ? 0 : p3 < 7.9 ? clamp((drop3 - 0.9) / 0.1, 0, 1) : clamp((8.55 - p3) / 0.6, 0, 1);
      updateFirstAnnot(yOf(raw[0] - shift3), tOp3, dOp3, bOp3, gOp3, drop3);

      updateWater(level3, t, drain3, refill3);
      updateValveAndStream(valve3, drain3, tray3, t);
      updateReadouts(hasCompletedDrain, true);
    },

    dispose() {
      els = {};
      activeStems = [];
      activeDots = [];
      activePins = [];
      incomingStems = [];
      incomingDots = [];
      incomingPins = [];
      ghostLines = [];
      ghostRings = [];
      hangerLines = [];
      hangerHeads = [];
      pulseTicks = [];
      flowDashes = [];
      bubbles = [];
      raw = [];
      centred = [];
      runningMeans = [];
      N = 0;
    },
  };
})());

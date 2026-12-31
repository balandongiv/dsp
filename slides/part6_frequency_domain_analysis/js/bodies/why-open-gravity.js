Scene.register('why-open-gravity', (() => {

  const cutLeft = 1277;
  const cutRight = 1487;
  const traceLeft = 1053;
  const traceRight = 1791;
  const centreY = 307;
  const rulerBase = 767;
  const pieceLength = cutRight - cutLeft;
  const cycleSeconds = 3;
  const heights = [15, 28, 56, 126, 56, 28, 15];

  let art;
  let binNodes;
  let cableLength;
  let currentStep = 1;

  function clamp(value) {
    return Math.min(1, Math.max(0, value));
  }

  function ease(value) {
    const progress = clamp(value);
    return progress * progress * (3 - 2 * progress);
  }

  function show(node, visible) {
    node.setAttribute('visibility', visible ? 'visible' : 'hidden');
  }

  function traceValue(x, t) {
    const sample = x + 126 * t;
    const carrier = 15 * Math.sin(sample / 9.2);
    const ripple = 6 * Math.sin(sample / 3.7 + Math.sin(sample / 21));
    return centreY + carrier + ripple + 3 * Math.sin(sample / 1.8);
  }

  function tracePath(left, right, time) {
    const points = [];
    const segments = Math.ceil((right - left) / 3);
    for (let point = 0; point <= segments; point += 1) {
      const x = left + (right - left) * point / segments;
      const mark = point === 0 ? 'M' : 'L';
      points.push(mark + x.toFixed(1) + ' ' + traceValue(x, time).toFixed(1));
    }
    return points.join(' ');
  }

  function runTrace(time) {
    art.trace.setAttribute('d', tracePath(traceLeft, traceRight, time));
    const position = art.cable.getPointAtLength((time * 164) % cableLength);
    art.signalPacket.setAttribute('transform', 'translate(' + position.x + ' ' + position.y + ')');
  }

  function animateCutter(phase) {
    const fall = ease((phase - 0.16) / 0.35);
    const lift = ease((phase - 0.63) / 0.34);
    const closure = fall * (1 - lift);
    art.blades.setAttribute('transform', 'translate(0 ' + (-24 + closure * 24) + ')');
    art.selection.setAttribute('opacity', closure * 0.38);
  }

  function drawPiece(time, releaseTime, phase) {
    const drop = ease((phase - 0.62) / 0.63);
    const visible = phase >= 0.62 && phase < 1.25;
    show(art.cutPiece, visible);
    if (!visible) return;

    // Keep both square edges and the exact trace frozen at the instant of the cut.
    const shrink = 1 - 0.42 * drop;
    const centreX = cutLeft + pieceLength / 2;
    art.cutTrace.setAttribute('d', tracePath(cutLeft, cutRight, Math.min(time, releaseTime)));
    art.cutPiece.setAttribute(
      'transform',
      'translate(' + centreX + ' ' + (centreY + 174 * drop) + ') scale(' + shrink + ' ' + shrink +
        ') translate(' + (-centreX) + ' ' + (-centreY) + ')'
    );
    art.cutPiece.setAttribute('opacity', 1 - ease((drop - 0.7) / 0.3));
  }

  function displayBins(phase, time) {
    const repeated = currentStep === 3;
    for (const [index, node] of binNodes.entries()) {
      const distance = Math.abs(index - 3);
      const arrival = 1.25 + distance * 0.08;
      const initialRise = ease((phase - arrival) / 0.42);
      const repeatArrival = 1.42 + distance * 0.18;
      const flow = ease((phase - repeatArrival) / 0.22);
      const settling = ease((phase - repeatArrival - 0.25) / 0.46);
      const pulse = flow * (1 - settling);
      const gain = repeated ? 1 + 0.12 * pulse : initialRise;
      const height = heights[index] * gain;

      // The first spectrum holds. Repeated cuts send a small accent along existing stems.
      node.setAttribute('y', rulerBase - height);
      node.setAttribute('height', height);
      node.setAttribute('width', 20 + (repeated ? 5 * pulse : 0));
      node.setAttribute('x', 1203 + index * 55 - (repeated ? 2.5 * pulse : 0));
    }

    const spreading = repeated && phase >= 1.39 && phase < 2.46;
    show(art.sideflow, spreading);
    if (spreading) {
      const elapsed = phase - 1.39;
      const fade = ease(elapsed / 0.15) * (1 - ease((elapsed - 0.64) / 0.43));
      art.sideflow.setAttribute('opacity', fade);
      art.flowLeft.setAttribute('stroke-dashoffset', -time * 45);
      art.flowRight.setAttribute('stroke-dashoffset', -time * 45);
    }
  }

  function setup(api) {
    const find = (part) => api.slide.querySelector('#why-open-gravity-' + part);
    art = {
      trace: find('trace'),
      signalPacket: find('signal-packet'),
      cable: find('cable'),
      blades: find('blades'),
      selection: find('selection'),
      fft: find('fft'),
      cutPiece: find('cut-piece'),
      cutTrace: find('cut-trace'),
      sideflow: find('sideflow'),
      flowLeft: find('flow-left'),
      flowRight: find('flow-right'),
    };
    cableLength = art.cable.getTotalLength();
    binNodes = heights.map((_, index) => find('bin-' + index));
    show(art.fft, false);
    show(art.cutPiece, false);
    show(art.sideflow, false);
  }

  function step(n) {
    currentStep = n;
    show(art.fft, n >= 2);
    show(art.cutPiece, false);
    show(art.sideflow, false);
  }

  function draw(api, t) {
    const elapsed = Math.max(0, t - api.stepStarted);
    const phase = elapsed % cycleSeconds;
    runTrace(t);
    animateCutter(phase);

    if (currentStep >= 2) {
      const transferPhase = currentStep === 2 ? Math.min(elapsed, cycleSeconds) : phase;
      const releaseTime = t - transferPhase + 0.62;
      drawPiece(t, releaseTime, transferPhase);
      displayBins(transferPhase, t);
    }
  }

  function dispose() {
    art = undefined;
    binNodes = undefined;
    currentStep = 1;
  }

  return { setup, step, draw, dispose };

})());

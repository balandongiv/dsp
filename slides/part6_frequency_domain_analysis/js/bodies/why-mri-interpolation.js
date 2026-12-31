Scene.register('why-mri-interpolation', (() => {

  const gridWidth = 224;
  const advancePerStep = 1.5;
  let currentStep = 1;
  let parts;
  let previousExtent = 0;
  let furthestExtent = 0;

  function clamp(value) {
    return Math.min(1, Math.max(0, value));
  }

  function ease(value) {
    const amount = clamp(value);
    return amount * amount * (3 - 2 * amount);
  }

  function show(node, visible) {
    node.setAttribute('visibility', visible ? 'visible' : 'hidden');
  }

  function translate(node, x, y = 0) {
    node.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')');
  }

  function setup(api) {
    const find = (name) => api.slide.querySelector('#why-mri-interpolation-' + name);
    parts = {
      originalSize: find('original-size'),
      coarse: find('coarse-motion'),
      coarseGrid: find('coarse-grid-lines'),
      display: find('expanded-display'),
      expandedTag: find('expanded-tag'),
      detail: find('detail-comparison'),
      movingReveal: find('moving-reveal'),
      seam: find('seam'),
      boundary: find('boundary'),
      contourHead: find('contour-head'),
      fine: find('fine-motion'),
      lamp: find('console-lamp'),
      dataPath: find('data-path'),
      pulse: find('data-pulse'),
    };
    parts.pathLength = parts.dataPath.getTotalLength();
    show(parts.display, false);
    show(parts.expandedTag, false);
    show(parts.detail, false);
    show(parts.fine, false);
  }

  function step(n) {
    previousExtent = n === 3 && currentStep === 2 ? furthestExtent : (n === 3 ? 0.5 : 0);
    currentStep = n;
    furthestExtent = previousExtent;

    show(parts.display, n >= 2);
    show(parts.expandedTag, n >= 2);
    show(parts.detail, n >= 3);
    show(parts.fine, false);
    show(parts.seam, n >= 2);
    parts.boundary.setAttribute('stroke-dashoffset', 100);
    show(parts.contourHead, false);
  }

  function traceInput(time) {
    const cycle = (time / 3.2) % 1;
    const position = parts.dataPath.getPointAtLength(cycle * parts.pathLength);
    const blink = 0.55 + 0.45 * (1 - ease(cycle / 0.2));
    translate(parts.pulse, position.x, position.y);
    parts.lamp.setAttribute('opacity', blink.toFixed(2));
  }

  function scanReference(time) {
    const cycle = (time / 3.4) % 1;
    const sweep = gridWidth * cycle;
    translate(parts.coarse, sweep);
    parts.coarse.setAttribute('opacity', (0.9 * ease(cycle / 0.1) * (1 - ease((cycle - 0.8) / 0.2))).toFixed(2));

    // The original size follows the scanning grid by one cell and then returns to its docking point.
    const cellPitch = 7;
    const active = currentStep === 1;
    const calibrationShift = cellPitch * Math.sin(Math.PI * 2 * cycle);
    translate(parts.coarseGrid, active ? calibrationShift : 0);
    translate(parts.originalSize, active ? calibrationShift : 0);
  }

  function moveDenseLattice(elapsed) {
    const target = currentStep === 2 ? 0.5 : 1;
    const motion = ease(elapsed / advancePerStep);
    const extent = previousExtent + (target - previousExtent) * motion;
    const front = gridWidth * extent;
    furthestExtent = extent;

    parts.movingReveal.setAttribute('width', front.toFixed(2));
    translate(parts.seam, front);
    show(parts.seam, extent > 0.01 && extent < 0.995);

    // The expanded size docks below the same field of view. The result holds when the sweep is complete.
    const docket = ease(elapsed / 0.9);
    const carry = currentStep === 2 ? (1 - docket) : 0;
    translate(parts.expandedTag, 29 * carry, -12 * carry);
    parts.expandedTag.setAttribute('opacity', (currentStep === 2 ? docket : 1).toFixed(3));

    if (currentStep === 3) {
      const contour = ease((elapsed - 0.36) / 1.55);
      parts.boundary.setAttribute('stroke-dashoffset', (100 * (1 - contour)).toFixed(2));
    }
  }

  function examineBoundary(elapsed) {
    const dwell = Math.max(0, elapsed - advancePerStep);
    const moving = currentStep === 3 && dwell > 0;
    show(parts.fine, moving);
    show(parts.contourHead, moving);
    if (!moving) return;

    // The tracing highlight travels across the same boundary after the finer lattice has settled.
    const cycle = (dwell / 3.6) % 1;
    const fade = ease(cycle / 0.15) * (1 - ease((cycle - 0.78) / 0.22));
    translate(parts.fine, gridWidth * cycle);
    parts.fine.setAttribute('opacity', (0.74 * fade).toFixed(2));

    // The short highlight loops along the fixed outline after its full trace is in place.
    // Offset units match the normalized path length, so wrap keeps the head on the same contour.
    const contourCycle = (dwell / 3.6) % 1;
    parts.contourHead.setAttribute('stroke-dashoffset', (-100 * contourCycle).toFixed(2));
    parts.contourHead.setAttribute('opacity', (0.9 * fade).toFixed(2));
  }

  function draw(api, t) {
    const elapsed = Math.max(0, t - api.stepStarted);
    traceInput(t);
    scanReference(t);

    if (currentStep >= 2) {
      moveDenseLattice(elapsed);
      examineBoundary(elapsed);
    }
  }

  function dispose() {
    parts = undefined;
    currentStep = 1;
    previousExtent = 0;
    furthestExtent = 0;
  }

  return { setup, step, draw, dispose };

})());

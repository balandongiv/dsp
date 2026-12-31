Scene.register('between-trays', (() => {

  const positions = [261, 415, 569, 723, 877, 1031, 1185];
  const centre = positions[2];
  const halfway = (positions[2] + positions[3]) / 2;
  const liftY = 449;
  const touchY = 558;
  const cycleSeconds = 4.4;
  const strengths = [0.19, 0.43, 0.96, 0.96, 0.43, 0.19, 0.09];

  let picture;
  let currentStep = 1;

  function clamp(value) {
    return Math.max(0, Math.min(value, 1));
  }

  function smooth(value) {
    const fraction = clamp(value);
    return fraction * fraction * (3 - 2 * fraction);
  }

  function show(node, visible) {
    node.setAttribute('visibility', visible ? 'visible' : 'hidden');
  }

  function opacity(node, amount) {
    node.setAttribute('opacity', amount.toFixed(3));
  }

  function press(elapsed) {
    const lower = smooth(elapsed / 0.46);
    const lift = smooth((elapsed - 0.54) / 0.46);
    return lower * (1 - lift);
  }

  function setup(api) {
    const find = (suffix) => api.slide.querySelector('#between-trays-' + suffix);
    picture = {
      handle: find('hand-stamp'),
      pad: find('solid-pad'),
      compact: find('compact-impression'),
      wide: find('wide-impressions'),
      sweep: find('sweep'),
      trayMarks: find('tray-marks'),
      wet: positions.map((_, index) => find('tray-mark-' + index)),
      ink: positions.map((_, index) => find('paper-print-' + index)),
    };
    show(picture.compact, false);
    show(picture.wide, false);
    show(picture.sweep, false);
    show(picture.trayMarks, false);
  }

  function step(n) {
    currentStep = n;
    show(picture.compact, n >= 2);
    show(picture.wide, n >= 2);
    show(picture.sweep, n >= 3);
    show(picture.trayMarks, true);
    for (const mark of picture.ink) mark.removeAttribute('transform');
  }

  function setStamp(x, y, load) {
    picture.handle.setAttribute('transform', 'translate(' + x.toFixed(2) + ' ' + y.toFixed(2) + ')');
    const squash = 1 - 0.16 * load;
    picture.pad.setAttribute('transform', 'scale(' + (1 + 0.07 * load) + ' ' + squash + ')');
  }

  function compareMarks(elapsed, time) {
    const compactProgress = currentStep === 1 ? smooth((elapsed - 0.43) / 0.25) : 1;
    show(picture.compact, compactProgress > 0);
    opacity(picture.compact, compactProgress);

    const roundTime = (time + 0.8) % cycleSeconds;
    const examineX = positions[0] - 25 + (positions[6] - positions[0] + 50) * smooth(roundTime / 3.7);
    const scanFade = smooth(roundTime / 0.28) * (1 - smooth((roundTime - 3.55) / 0.65));
    if (currentStep === 3) {
      picture.sweep.setAttribute('transform', 'translate(' + (examineX - 12).toFixed(2) + ' 0)');
      opacity(picture.sweep, scanFade);
    }

    for (let index = 0; index < positions.length; index += 1) {
      const distance = index < 3 ? 2 - index : index - 3;
      const contact = 0.55 + 0.43 + distance * 0.09;
      const secondProgress = currentStep === 2 ? smooth((elapsed - contact) / 0.24) : 1;
      const scan = currentStep === 3 ? scanFade * Math.exp(-Math.pow((positions[index] - examineX) / 32, 2)) : 0;

      if (currentStep === 1) {
        opacity(picture.wet[index], index === 2 ? compactProgress : 0);
      } else {
        // The pigment nearest the point halfway between trays is equally strong on the two sides.
        const previous = index === 2 ? 1 : 0;
        opacity(picture.wet[index], previous * (1 - secondProgress) + strengths[index] * secondProgress);
        opacity(picture.ink[index], Math.min(1, secondProgress * strengths[index] + 0.15 * scan));
      }
    }
  }

  function reflectInspection(elapsed, time) {
    if (currentStep !== 3) return;
    const cycle = (time + 0.8) % cycleSeconds;
    const travelled = smooth(cycle / 3.7);
    const cursor = positions[0] + (positions[6] - positions[0]) * travelled;
    const visible = smooth(elapsed / 0.6) * (1 - smooth((cycle - 3.55) / 0.65));
    for (let index = 0; index < positions.length; index += 1) {
      const proximity = Math.exp(-Math.pow((positions[index] - cursor) / 48, 2));
      const horizontal = 1 + 0.08 * visible * proximity;
      const x = positions[index];
      picture.ink[index].setAttribute(
        'transform', 'translate(' + x + ' 0) scale(' + horizontal + ' 1) translate(' + (-x) + ' 0)'
      );
    }
  }

  function draw(api, t) {
    const elapsed = Math.max(0, t - api.stepStarted);
    const cycle = elapsed % cycleSeconds;
    let x = centre;
    let y = liftY;
    let load = 0;

    if (currentStep === 1) {
      load = press(cycle);
      y += (touchY - liftY) * load;
    } else if (currentStep === 2) {
      const shifting = smooth(elapsed / 0.52);
      x += (halfway - centre) * shifting;
      const local = cycle - 0.55;
      load = press(local);
      y += (touchY - liftY) * load;
    } else {
      // Remove the stamp vertically before carrying it clear of the paper.
      x = halfway - 426 * smooth((elapsed - 0.22) / 1.02);
      y -= 12 * smooth(elapsed / 0.24);
    }

    const beyondPrint = currentStep === 3 || cycle > 1.9;
    const relaxedHand = beyondPrint ? 1.5 * Math.sin(t * 3.2) : 0;
    setStamp(x, y + relaxedHand, Math.max(0, (load - 0.87) / 0.13));

    // The marks remain fixed to the paper while the inspection moves along the row.
    compareMarks(elapsed, t);
    reflectInspection(elapsed, t);
  }

  function dispose() {
    picture = undefined;
    currentStep = 1;
  }

  return { setup, step, draw, dispose };

})());

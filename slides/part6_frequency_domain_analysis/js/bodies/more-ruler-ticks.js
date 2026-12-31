Scene.register('more-ruler-ticks', (() => {
  const summit = { x: 906, y: 390 };
  const coarseRail = { left: 178, right: 1693, top: 727 };
  const fineRail = { top: 798 };
  const travelTime = 2;
  const dropTime = 0.72;
  const pinTravel = 56;
  let parts;
  let currentStep = 1;

  function clamp(value) {
    return Math.min(1, Math.max(0, value));
  }

  function smooth(value) {
    const fraction = clamp(value);
    return fraction * fraction * (3 - 2 * fraction);
  }

  function translate(element, x, y) {
    element.setAttribute('transform', 'translate(' + x + ' ' + y + ')');
  }

  function opacity(element, value) {
    element.setAttribute('opacity', value);
  }

  function slideUnderHill(part, position) {
    // The strip is fully off the left edge at the start, and its ticks stop
    // at the fixed coordinates shared with the summit's projection.
    const distance = -coarseRail.right - 8;
    translate(part, distance * (1 - position), 0);
  }

  function flutterFlag(flag, x, y, direction, time, phase) {
    // The flag's mast and the pin stay fixed on the measured tick.
    // Only the unsupported edge of the cloth moves in the wind.
    const tipX = x + 36 * direction;
    const midX = x + 18 * direction;
    const wave = 3.4 * Math.sin(time * 3.5 + phase);
    const path = 'M' + x + ' ' + y + ' V' + (y - 51) +
      ' Q' + midX + ' ' + (y - 47 - wave) + ' ' + tipX + ' ' + (y - 43 + wave) +
      ' Q' + midX + ' ' + (y - 39 - wave) + ' ' + x + ' ' + (y - 31);
    flag.firstElementChild.setAttribute('d', path);
  }

  function animatePins(time, fall) {
    const height = -pinTravel * (1 - fall * fall);
    translate(parts.leftPin, 0, height);
    translate(parts.rightPin, 0, height);
    opacity(parts.leftPin, smooth(fall * 2.7));
    opacity(parts.rightPin, smooth(fall * 2.7));
    flutterFlag(parts.leftPin, 816, coarseRail.top + 1, -1, time, 0.3);
    flutterFlag(parts.rightPin, 936, coarseRail.top + 1, 1, time, 1.4);
  }

  function projectSummit(output, fraction, opacityValue) {
    const guide = parts.coarseGuide.firstElementChild;
    const tip = summit.y + (output - summit.y) * fraction;
    guide.setAttribute('d', 'M' + summit.x + ' ' + summit.y + ' V' + tip);
    opacity(parts.coarseGuide, opacityValue);
  }

  function lowerPlumb(fall, time, age) {
    const length = fineRail.top + 1 - summit.y;
    const gravityFall = fall * fall;
    const tipY = summit.y + length * gravityFall;
    const settling = Math.max(0, age - travelTime - dropTime);
    const swing = 5 * Math.sin(time * 6) * Math.exp(-settling * 4) * Math.sin(fall * Math.PI);
    const cord = parts.plumb.firstElementChild;
    const weight = parts.plumb.children[1];
    cord.setAttribute('x2', summit.x + swing);
    cord.setAttribute('y2', tipY - 20);
    translate(weight, swing, tipY - 799);
    opacity(parts.plumb.lastElementChild, fall >= 1 ? 1 : 0);
    opacity(parts.plumb, smooth(fall * 2.3));
    const highlight = fall >= 1 ? 0.88 + 0.12 * Math.sin(time * 3.1) : 0;
    opacity(parts.fineTick, highlight);
  }

  function animateLandscape(time) {
    // High and low clouds drift at different speeds. The hill itself is
    // never transformed, so the reference retains exactly the same shape.
    translate(parts.westClouds, 14 * Math.sin(time * 0.23), 0);
    translate(parts.eastClouds, 11 * Math.sin(time * 0.31 + 1), 0);
    const breath = 1 + 0.024 * Math.sin(time * 2.4);
    parts.sheep.setAttribute('transform', 'translate(768 601) scale(1 ' + breath + ')');
  }

  return {
    setup(api) {
      const find = name => api.slide.querySelector('#more-ruler-ticks-' + name);
      parts = {
        coarse: find('coarse'),
        fine: find('fine'),
        westClouds: find('cloud-west'),
        eastClouds: find('cloud-east'),
        sheep: find('sheep'),
        coarseGuide: find('coarse-line'),
        leftPin: find('pin-left'),
        rightPin: find('pin-right'),
        plumb: find('plumb'),
        fineTick: find('fine-tick')
      };
      parts.coarseGuide.firstElementChild.setAttribute('stroke-dasharray', '7 9');
      currentStep = 1;
    },

    step(n) {
      currentStep = n;
    },

    draw(api, time) {
      const age = Math.max(0, time - (api.stepStarted ?? 0));
      const insertion = smooth(age / travelTime);
      const fall = clamp((age - travelTime) / dropTime);
      const comparingFine = currentStep === 2;

      animateLandscape(time);
      slideUnderHill(parts.coarse, comparingFine ? 1 : insertion);
      opacity(parts.coarse, 1);
      slideUnderHill(parts.fine, insertion);
      opacity(parts.fine, comparingFine ? 1 : 0);

      if (comparingFine) {
        animatePins(time, 1);
        projectSummit(coarseRail.top, 1, 1 - smooth(fall));
        lowerPlumb(fall, time, age);
      } else {
        animatePins(time, fall);
        projectSummit(coarseRail.top, fall, smooth(fall * 2));
        opacity(parts.plumb, 0);
        opacity(parts.fineTick, 0);
      }
    },

    dispose() {
      parts = null;
    }
  };
})());

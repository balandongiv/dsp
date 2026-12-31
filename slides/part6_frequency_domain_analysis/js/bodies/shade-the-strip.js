Scene.register('shade-the-strip', (() => {
  const INSERT_SECONDS = 1.6;
  const LOWER_SECONDS = 2;
  const COMPARE_SECONDS = 1.35;
  const STRIPE_COUNT = 25;
  const EDGE_LIMIT = 0.26;
  const FINAL_DROP = 130;
  const INITIAL_SHIFT = -355;
  const LIFT_HEIGHT = 78;

  let step = 1;
  let paper;
  let stencil;
  let originalEdges;
  let result;
  let stripes;
  let frosting;
  let frostedEdges;
  let hands;

  function clamp(value) {
    return Math.max(0, Math.min(1, value));
  }

  function ease(progress) {
    return progress ** 2 * (3 - 2 * progress);
  }

  // The sheet travels as a single piece. Once the paper settles, all subsequent
  // steps use the same sample positions and the same centre stripe.
  function positionPaper(elapsed) {
    const travel = step === 1 ? ease(clamp(elapsed / INSERT_SECONDS)) : 1;
    const displacement = INITIAL_SHIFT * (1 - travel);
    paper.setAttribute('transform', 'translate(' + displacement + ' 0)');
  }

  // Treat the local stencil transmission as a multiplier on each original stripe.
  // The outermost weights reach zero. The centre transmission is exactly one.
  function prepareStripe(index, find) {
    const fraction = index / (STRIPE_COUNT - 1);
    const transmission = (1 - Math.cos(2 * Math.PI * fraction)) / 2;
    const stripe = find('stripe-' + index);
    return {
      stripe,
      transmission,
      original: transmission <= EDGE_LIMIT ? find('original-' + index) : null,
      guide: transmission <= EDGE_LIMIT ? find('guide-' + index) : null,
    };
  }

  // The sheet remains level while the two grips carry it down. Frosting is visible
  // in the air and transfers visual emphasis to the weighted ink at contact.
  function updateSheet(height, contact, time) {
    stencil.setAttribute('transform', 'translate(0 ' + height + ')');
    frosting.setAttribute('opacity', 1 - contact);
    frostedEdges.setAttribute('opacity', 1 - contact);
    const restingGrip = 1.4 * Math.sin(time * 2.2) * contact;
    hands.setAttribute('transform', 'translate(0 ' + restingGrip + ')');
  }

  function lowerStencil(elapsed, time) {
    let lowered = 0;
    if (step === 2) {
      lowered = ease(clamp(elapsed / LOWER_SECONDS));
    }
    if (step === 3) {
      lowered = 1;
    }

    // Small vertical hand motion is transmitted to the raised sheet. Once the
    // sheet rests over the samples the hands keep their grip without lifting it.
    const hovering = (1 - lowered) * 2.4 * Math.sin(time * 3.2);
    const height = FINAL_DROP * lowered + hovering;
    const contact = ease(clamp((lowered - 0.72) / 0.28));
    updateSheet(height, contact, time);

    for (const { stripe, transmission } of stripes) {
      const weightedOpacity = 1 - lowered * (1 - transmission);
      stripe.setAttribute('opacity', weightedOpacity.toFixed(3));
    }
    return lowered;
  }

  function compareEdges(elapsed) {
    const comparing = step === 3;
    originalEdges.setAttribute('visibility', comparing ? 'visible' : 'hidden');
    if (!comparing) {
      return;
    }

    // Every dashed outline starts in its source slot. The end copies lift first.
    // The small inward delay keeps the eye on the end weighting.
    for (const { original, guide, transmission } of stripes) {
      if (!original) {
        continue;
      }
      const rise = ease(clamp((elapsed - transmission * 0.7) / COMPARE_SECONDS));
      original.setAttribute('transform', 'translate(0 ' + (-LIFT_HEIGHT * rise) + ')');
      original.setAttribute('opacity', rise.toFixed(3));

      // Anchor each dashed original to the same paper slot as the faint result.
      // The guide grows only as the reference rises, so its base never moves.
      guide.setAttribute('y1', 672 - LIFT_HEIGHT * rise);
      guide.setAttribute('opacity', (0.48 * rise).toFixed(3));
    }
  }

  // The wrists continue to settle against the handle, but the weighted samples
  // and dashed reference copies stay anchored once their actions are complete.
  function updateResult(lowered) {
    const visible = step === 3 || (step === 2 && lowered >= 0.995);
    result.setAttribute('visibility', visible ? 'visible' : 'hidden');
  }

  return {
    setup(api) {
      const find = (name) => api.slide.querySelector('#shade-the-strip-' + name);
      paper = find('paper');
      stencil = find('stencil-assembly');
      hands = find('hands');
      frosting = find('frosting');
      frostedEdges = find('frosted-edges');
      originalEdges = find('comparison');
      result = find('result');
      stripes = Array.from({ length: STRIPE_COUNT }, (_, index) => prepareStripe(index, find));
      step = 1;
    },

    step(n) {
      step = n;
    },

    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      positionPaper(elapsed);
      const lowered = lowerStencil(elapsed, t);
      compareEdges(elapsed);
      updateResult(lowered);
    },

    dispose() {
      paper = null;
      stencil = null;
      hands = null;
      originalEdges = null;
      result = null;
      stripes = null;
      frosting = null;
      frostedEdges = null;
    },
  };
})());

Scene.register('why-hard-cut', (() => {
  let elements;
  let step = 1;
  const clamp = (value) => Math.max(0, Math.min(1, value));
  const set = (name, attribute, value) => elements[name].setAttribute(attribute, value);
  const show = (name, visible) => set(name, 'visibility', visible ? 'visible' : 'hidden');
  const FEED_SECONDS = 2;
  const BLADE_CONTACT = 0.56;
  const RECONSTRUCTION_SECONDS = 2.7;
  const IMAGE_LEFT = 1250;
  const IMAGE_WIDTH = 525;
  const ARTIFACT_RIGHT = 1545;
  const COLUMNS = 64;
  const LINK_DASH_PERIOD = 19;
  const LINK_FLOW_SPEED = 28;
  const ROLLER_COUNT = 9;
  let tracePath;
  let traceLength;

  function smooth(value) {
    const progress = clamp(value);
    return progress * progress * (3 - 2 * progress);
  }

  // The feed moves on a fixed conveyor. Clips represent the square truncation before the
  // retained strip enters the press. Offcut travel ends behind the basket front.
  function feedStrip(age) {
    // The mask and film share a fixed datum. The two cutoffs leave only the centre of the strip.
    const feed = clamp(age / FEED_SECONDS);
    const slide = step === 1 ? feed : 1;
    set('film-in', 'transform', 'translate(' + (-220 + 344 * slide) + ' 0)');
    set('film-out', 'transform', 'translate(' + (418 + 159 * slide) + ' 0)');
    const down = smooth((feed - BLADE_CONTACT) / 0.14);
    const up = smooth((feed - 0.8) / 0.18);
    set('blades', 'transform', 'translate(0 ' + (step === 1 ? 17 * (down - up) : 0) + ')');

    const firstDrop = step === 1 ? clamp((feed - 0.68) / 0.31) : 1;
    const secondDrop = step === 1 ? clamp((feed - 0.73) / 0.26) : 1;
    show('offcut-top', firstDrop > 0);
    show('offcut-bottom', secondDrop > 0);
    set('offcut-top', 'transform',
      'translate(' + (715 - 46 * firstDrop) + ' ' + (698 + 74 * firstDrop ** 2) + ')');
    set('offcut-bottom', 'transform',
      'translate(' + (813 - 93 * secondDrop) + ' ' + (700 + 91 * secondDrop ** 2) + ')');
  }

  // Time is continuous across steps, so the idle mechanism never resets at an arrow press.
  function spinMechanism(t) {
    // Rollers and the press drive keep turning through every step.
    for (let i = 0; i < ROLLER_COUNT; i += 1) {
      set('roller-' + i, 'transform', 'translate(' + (19 + i * 89) + ' 724) rotate(' + t * 115 + ')');
    }
    set('wheel', 'transform', 'rotate(' + t * 58 + ' 977 614)');
    set('left-gauge-hand', 'transform', 'rotate(' + (-25 + 8 * Math.sin(t * 3)) + ' 846 446)');
    set('right-gauge-hand', 'transform', 'rotate(' + (26 + 6 * Math.sin(t * 2.1)) + ' 983 446)');
  }

  // A quantized clip advances one column at a time. Replaying the scan in the final step
  // keeps the previous reconstruction visible and leads the eye from blade to stripe.
  function reconstruct(age) {
    // Pass two scans over the completed image while keeping its finding visible.
    const progress = clamp(age / RECONSTRUCTION_SECONDS);
    const completeColumns = Math.floor(progress * COLUMNS);
    const visibleWidth = IMAGE_WIDTH * completeColumns / COLUMNS;
    const x = IMAGE_LEFT + visibleWidth;
    set('reveal', 'width', step === 1 ? 0 : step === 2 ? visibleWidth : IMAGE_WIDTH);
    set('scan', 'transform', 'translate(' + x + ' 0)');
    show('scan', step >= 2 && progress < 1);
    show('annotation', step >= 3 || (step === 2 && x >= ARTIFACT_RIGHT));
    show('cause-trace', step === 3);
    if (step === 3) {
      const line = tracePath;
      const fraction = clamp(age / RECONSTRUCTION_SECONDS);
      const point = tracePath.getPointAtLength(traceLength * fraction);
      set('trace-dot', 'cx', point.x);
      set('trace-dot', 'cy', point.y);
      set('trace-dot', 'opacity', fraction < 1 ? 1 : 0);
    }
  }

  function updateOutputFlow(time, age) {
    const flow = -(time * LINK_FLOW_SPEED) % LINK_DASH_PERIOD;
    const strength = step >= 2 ? clamp(age / 0.35) : 0;
    set('output-flow', 'stroke-dashoffset', flow);
    set('output-flow', 'opacity', strength);
  }

  return {
    setup(api) {
      const names = [
        'output-flow',
        "film-in",
        "film-out",
        "blades",
        "offcut-top",
        "offcut-bottom",
        "wheel",
        "left-gauge-hand",
        "right-gauge-hand",
        "reveal",
        "scan",
        "annotation",
        "cause-trace",
        "trace-dot",
        "roller-0",
        "roller-1",
        "roller-2",
        "roller-3",
        "roller-4",
        "roller-5",
        "roller-6",
        "roller-7",
        "roller-8"
      ];
      elements = Object.fromEntries(names.map((name) => [name, api.slide.querySelector('#why-hard-cut-' + name)]));
      tracePath = elements["cause-trace"].firstElementChild;
      traceLength = tracePath.getTotalLength();
      step = 1;
    },
    step(n) {
      step = n;
    },
    draw(api, t) {
      const age = Math.max(0, t - api.stepStarted);
      // The pipe carries the reconstruction output once the second step begins.
      // Its enclosed dash motion leaves the finished scan and annotation steady.
      updateOutputFlow(t, age);
      feedStrip(age);
      spinMechanism(t);
      reconstruct(age);
    },
    dispose() {
      elements = null;
      tracePath = null;
    },
  };
})());

// SVG geometry and timing use slide units. Conveyor motion is illustrative.

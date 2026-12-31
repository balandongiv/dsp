Scene.register('size-area-shelf', (() => {

  let parts, step, previous, started;
  // Each stage has its own local clock. A direct jump completes earlier
  // stages instantly. A repeated step notification leaves its clock alone.
  function phase(stage, elapsed, delay, duration) {
    if (step < stage) return 0;
    if (step > stage) return 1;
    return ease((elapsed - delay) / duration);
  }

  function translate(id, x, y) {
    move(id, 'translate(' + x + ' ' + y + ')');
  }

  function around(id, x, y, angle) {
    move(id, 'rotate(' + angle + ' ' + x + ' ' + y + ')');
  }

  function scale(id, sx, sy) {
    move(id, 'scale(' + sx + ' ' + sy + ')');
  }

  function opacity(id, value) {
    set(id, 'opacity', ramp(value));
  }
  const set = (id, key, value) => parts[id].setAttribute(key, value);
  const move = (id, value) => set(id, 'transform', value);
  const show = (id, yes) => set(id, 'visibility', yes ? 'visible' : 'hidden');
  const ramp = x => Math.min(1, Math.max(0, x));
  const ease = x => ramp(x) ** 2 * (3 - 2 * ramp(x));
  return {
    setup(api) {
      parts = {};
      step = 0;
      previous = 0;
      started = 0;
      for (const el of api.slide.querySelectorAll('[id^="size-area-shelf-"]')) {
        parts[el.id.slice('size-area-shelf-'.length)] = el;
      }
    },
    step(n, api) {
      if (step === n) return;
      previous = step;
      started = api.stepStarted;
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - started);

      // A single unit of length spans 110 pixels. The two boards
      // have fixed feet and the rule extends from the same baseline.
      const rise = phase(1, elapsed, 0, 1);
      const turn = phase(2, elapsed, 0, .85);
      const fold = phase(2, elapsed, .85, .7);
      const drop = phase(2, elapsed, 1.55, .9);
      const squeeze = phase(3, elapsed, .25, 1.2);
      show('area', step >= 2);
      // A direct jump to the third stage already has the half tiles
      // seated. A return to the first stage hides all later work.
      const showTransfer = step === 2 && drop > 0 && drop < 1;
      if (showTransfer) {
        opacity('area', 1);
      }
      show('unit', step >= 3);

      function measure(index, height) {
        const fraction = Math.max(.001, rise);
        scale('rise' + index, 1, fraction);
        scale('rule' + index, 1, fraction);

        // The sliding index follows the marks on the extended rule.
        // Its travel reverses at the endpoints without erasing the height.
        const sweep = .5 - .46 * Math.cos(t * 2.5 + index);
        translate('cursor' + index, 0, -height * fraction * sweep);
      }

      function unfold(index, height) {
        const pivot = -height / 2;
        const angle = turn * Math.PI / 2;
        const extent = Math.max(.001, Math.sin(angle));
        const swing = 'swing' + index;
        show('square' + index, turn > 0);
        // The leading edge of the hinged copy swings away from the
        // upright. The face opens into the space behind the leading edge.
        scale(swing, extent, 1);
        const leaf = 'leaf' + index;
        const projection = Math.cos(Math.PI * fold);
        move(leaf, 'translate(0 ' + pivot + ') scale(1 ' + projection +
          ') translate(0 ' + (-pivot) + ')');
        show(leaf, fold < 1);
        show('hinges' + index, drop === 0);
        // The folded flap stays behind the retained half until the
        // transfer starts. Its hinge stays attached to the moving tile.
        if (fold > .5 && drop === 0) {
          opacity(leaf, 1);
        }
        // Keep the measured side and hinge on the shelf. Only the
        // lower half descends, with its bottom landing on the tray.
        translate('half' + index, 0, 242 * drop);
        show('half' + index, drop < 1);
      }

      function compress(index, height) {
        const area = height * height / 2;
        const pressure = .025 * Math.sin(3 * t + index);
        const width = height * (1 - squeeze * (.25 - pressure));
        // A short squeeze of the handle changes both boundaries.
        // The left wall follows the right by the same distance.
        // The hand must stay clear of the upper shelf and the growing
        // fill, so it is attached to the outside face of the right jaw.
        const jaw = width / 2;
        const depth = area / width;
        const name = 'fill' + index;
        show(name, drop === 1);
        // The reference fill is 220 by 110. Keeping its lower edge
        // fixed means the entire change in height is visible at the top.
        scale(name, width / 220, depth / 110);
        for (const sign of [-1, 1]) {
          const key = index + String(sign);
          const wall = 'wall' + key;
          const hand = 'hand' + key;
          const edge = sign * jaw;
          move(wall, 'translate(' + edge + ' 0) scale(' + sign + ' 1)');
          show(hand, step === 3 && sign === 1);
          if (step === 3 && sign === 1) {
            const approach = 24 * (1 - ease(elapsed / .25));
            translate(hand, approach, 0);
          }
        }
      }

      for (const [index, height] of [220, 110].entries()) {
        measure(index, height);
        unfold(index, height);
        compress(index, height);
      }

    },
    dispose() {
      parts = null;
    }
  };
})());

Scene.register('why-neutral', (() => {
  let parts, step;
  const part = name => parts[name];
  const transform = (name, value) => part(name).setAttribute('transform', value);
  const show = (name, value) => part(name).setAttribute('opacity', value);
  return {
    setup(api) {
      parts = {};
      for (const node of api.slide.querySelectorAll('[id^="why-neutral-"]')) {
        parts[node.id.slice(12)] = node;
      }
      // Each feeder follows its own bend to the terminals. The exposed core
      // runs from the last junction to the cabinet, underneath the floor.
      const namespace = 'http://www.w3.org/2000/svg';
      for (const [name, count] of [['wire', 14], ['supply', 9], ['branch', 3]]) {
        for (let index = 0; index < (name === 'wire' ? 1 : 3); index++) {
          const path = part(name === 'wire' ? name : name + index);
          path.marks = [];
          // Keep the tips and the tails inside the cable, including around
          // the elbow. The marks are open so the conductor stays visible.
          const tip = name === 'wire' ? 9 : 6;
          const wing = name === 'wire' ? 10 : 6;
          const tail = name === 'wire' ? 9 : 5;
          const outline = [
            'M', -tail, -wing,
            'L', tip, 0,
            'L', -tail, wing,
          ].join(' ');
          path.lengthPx = path.getTotalLength();
          for (let j = 0; j < count; j++) {
            const mark = document.createElementNS(namespace, 'path');
            mark.setAttribute('d', outline);
            mark.setAttribute('stroke', name === 'supply' ? 'var(--sk-blue-mid)' : 'var(--sk-accent)');
            mark.setAttribute('stroke-width', 6);
            mark.setAttribute('fill', 'none');
            path.parentNode.appendChild(mark);
            path.marks.push(mark);
          }
        }
      }
    },
    step(n) {
      step = n;
    },
    draw(api, t, dt) {
      const elapsed = Math.max(0, t - api.stepStarted);
      const ease = Math.min(1, elapsed * 2);
      // The three paths have different lengths. Interpolate along their
      // actual centerlines to keep each chevron aligned with the copper.
      const move = (name, phase) => {
        const path = part(name);
        path.marks.forEach((mark, index) => {
          const fraction = (phase + index / path.marks.length) % 1;
          const offset = fraction * path.lengthPx;
          mark.distance = offset;
          const point = path.getPointAtLength(offset);
          const before = path.getPointAtLength(Math.max(0, offset - 5));
          const next = path.getPointAtLength(Math.min(path.lengthPx, offset + 5));
          const angle = Math.atan2(next.y - before.y, next.x - before.x) * 180 / Math.PI;
          mark.setAttribute('transform', 'translate(' + point.x + ' ' + point.y + ') rotate(' + angle + ')');
          mark.setAttribute('opacity', Math.min(1, offset / 20, (path.lengthPx - offset) / 20));
        });
      };
      // A full passage takes two screen seconds on the supply side.
      // The three contributions have a common phase. A single moving
      // train along the shared wire shows their common return route.
      const supplyPeriod = 2;
      const harmonicPeriod = supplyPeriod / 3;
      for (let i = 0; i < 3; i++) {
        move('supply' + i, t / supplyPeriod + i / 3);
        if (step >= 3) move('branch' + i, t / harmonicPeriod);
      }
      // Reveal the shared return first. On the final cue the branch
      // markings extend from each load down to the junctions.
      const trace = step < 3 ? 0 : Math.min(1, elapsed / 0.7);
      for (let i = 0; i < 3; i++) {
        const branch = part('branch' + i);
        const distance = branch.lengthPx;
        branch.setAttribute('stroke-dasharray', distance + ' ' + distance);
        branch.setAttribute('stroke-dashoffset', distance * (1 - trace));
        for (const mark of branch.marks) {
          const position = mark.distance;
          if (position && step === 3) {
            const y = 564 + position;
            if (y > 564 + distance * trace) mark.setAttribute('opacity', 0);
          }
        }
      }
      show('returns', step >= 3 ? ease : 0);
      show('flow', step >= 2 ? (step === 2 ? ease : 1) : 0);
      if (step >= 2) move('wire', t / harmonicPeriod);
      // The plate follows the direction of the return current once,
      // coming to rest below the middle of the cable. Its final position
      // is also used on a direct jump to the last step.
      // Use the travel time of the slower feeder for the plate. This
      // leaves the faster chevrons legible as they pass above the words.
      // Ease out at the end rather than stopping the plate abruptly.
      const distanceToCenter = 650;
      const plateDuration = supplyPeriod;
      const progress = Math.min(1, elapsed / plateDuration);
      const easedProgress = progress * progress * (3 - 2 * progress);
      const travel = step === 1 ? 0 : step === 2 ? easedProgress : 1;
      transform('neutral', 'translate(' + (-distanceToCenter * travel) + ' 0)');
    },
    dispose() {
      parts = null;
    },
  };
})());


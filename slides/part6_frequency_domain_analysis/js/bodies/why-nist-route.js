Scene.register('why-nist-route', (() => {
  let parts, step;
  const set = (key, attr, value) => parts[key].setAttribute(attr, value);
  const move = (key, x, y, extra = '') => set(key, 'transform', 'translate(' + x + ' ' + y + ') ' + extra);
  const show = (key, value) => set(key, 'opacity', value);
  const ease = x => {
    const u = Math.min(1, Math.max(0, x));
    return u * u * (3 - 2 * u);
  };
  return {
    setup(api) {
      parts = {};
      for (const node of api.slide.querySelectorAll('[id^="why-nist-route-"]')) {
        parts[node.id.slice('why-nist-route-'.length)] = node;
      }
      step = 1;
    },
    step(n) {
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);

      // Eight samples are taken in order along the same moving trace. A sample's
      // lane depends on its position, so consecutive arrivals use opposite loops.
      const duration = 3;
      const left = 940;
      const right = 1740;
      const firstCenter = 1100;
      const secondCenter = 1470;
      const centerY = 557;
      const radiusX = 143;
      const radiusY = 87;
      const count = 8;
      const period = 200;
      const phase = t % duration / duration;
      const cursor = left + (right - left) * phase;
      const sweep = step === 1 ? elapsed / duration : 1;
      const revolution = step === 2 ? ease(elapsed / 2.2) : Number(step > 2);
      const merge = step === 2 ? ease((elapsed - 2.2) / 1.1) : Number(step > 2);
      const road = parts.route;
      const length = road.getTotalLength();
      const directRun = step === 3 ? elapsed / 3.8 : 0;
      const reached = step === 3 ? ease((elapsed - 3.8) / 0.85) : ease((elapsed - 3.3) / 0.8);
      move('cursor', cursor, 0);
      show('direct', step === 3 ? 0.7 : 0);
      show('ruler', step >= 2 ? 1 : 0);
      // Keep the first result visible as the direct comparison is drawn over it.
      const previous = step === 3 ? 1 : 0;
      for (let i = 0; i < 4; i++) {
        show('outline' + i, previous);
      }
      const flagLift = 3 * Math.sin(t * 3.3);
      move('flag', 0, 0, 'rotate(' + flagLift + ' 1358 267)');
      for (let i = 0; i < 4; i++) {
        const rise = step === 1 ? 0 : reached;
        const line = 'bar' + i;
        const height = Math.max(0.001, rise);
        move(line, 1521 + i * 66, 372, 'scale(1 ' + height + ')');
        show(line, rise);
      }

      // Each sample leaves the trace only after the sweep touches its position.
      // The four entry points are staggered around a loop, with the lead cart
      // closing a clockwise circuit before the results climb the common branch.
      for (let i = 0; i < count; i++) {
        const position = (i + 0.5) / count;
        const originX = left + (right - left) * position;
        const originY = 769 - 47 * Math.sin(2 * Math.PI * (originX - left) / period);
        const parity = i % 2;
        const centerX = parity ? secondCenter : firstCenter;
        const index = Math.floor(i / 2);
        const startAngle = Math.PI / 2 + index * Math.PI / 2;
        const angle = startAngle + revolution * Math.PI * 2;
        const loopX = centerX + radiusX * Math.cos(angle);
        const loopY = centerY + radiusY * Math.sin(angle);
        const fall = step === 1 ? ease((sweep - position) * 5) : 1;
        const arc = Math.sin(Math.PI * fall);
        const enterX = originX + (loopX - originX) * fall;
        const enterY = originY + (loopY - originY) * fall - 40 * arc;
        const toJunction = ease(merge * 2);
        const toRuler = ease(merge * 2 - 1);
        const junctionX = enterX + (1285 - enterX) * toJunction;
        const junctionY = enterY + (413 - enterY) * toJunction;
        const x = junctionX + (1450 - junctionX) * toRuler;
        const y = junctionY + (369 - junctionY) * toRuler;
        const key = 'sample' + i;
        move(key, x, y);
        show(key, 1 - ease((merge - 0.85) / 0.15));
      }

      // The long route deliberately reuses the same result marks. Its train of
      // pale carts follows the bends by arc length, keeping a fixed spacing
      // along the road instead of cutting across the hairpins.
      const trainLength = 20;
      const separation = 0.032;
      const passage = 1 - separation * (trainLength - 1);
      for (let i = 0; i < trainLength; i++) {
        const key = 'ghost' + i;
        const u = (directRun - i * separation) / passage;
        const progress = Math.min(1, Math.max(0, u));
        const point = road.getPointAtLength(progress * length);
        const entry = ease(u * 14);
        const exit = 1 - ease((u - 0.92) / 0.08);
        const visible = step === 3 ? entry * exit : 0;
        move(key, point.x, point.y);
        show(key, visible);
      }

      // Wind on the summit and the moving trace continue after the comparison.
      // The wave's recording interval remains three seconds throughout.
      const pulse = Math.sin(t * 2 * Math.PI / duration);
      const cursorHead = parts.cursor.lastElementChild;
      cursorHead.setAttribute('width', 20 + 2 * pulse);
      const sign = parts.sign;
      sign.setAttribute('transform', 'rotate(' + 0.4 * Math.sin(t * 1.8) + ' 810 467)');
      const trace = parts.wave.querySelector('path:nth-of-type(2)');
      trace.setAttribute('stroke-dasharray', '22 3');
      trace.setAttribute('stroke-dashoffset', -t * 48);

    },
    dispose() {
      parts = null;
    },
  };
})());

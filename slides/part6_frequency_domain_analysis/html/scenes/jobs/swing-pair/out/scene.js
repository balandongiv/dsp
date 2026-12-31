Scene.register('swing-pair', (() => {
  let parts, step;
  const part = name => parts[name];
  const transform = (name, value) => part(name).setAttribute('transform', value);
  const show = (name, value) => part(name).setAttribute('opacity', value);
  return {
    setup(api) {
      parts = {};
      for (const node of api.slide.querySelectorAll('[id^="swing-pair-"]')) {
        parts[node.id.slice(11)] = node;
      }
      // The two swing assemblies use an identical local coordinate
      // system. The pivot stays fixed at the top of the ropes, and the
      // seat moves along a circle whose radius is the suspension length.
      const pivotHeight = 432;
      const ropeLength = 266;
      const reach = 160;
      const angleLimit = Math.asin(reach / ropeLength);
      const cycleSeconds = 2;
      const angularSpeed = 2 * Math.PI / cycleSeconds;
      const swings = [
        { key: 'blue', center: 680, delay: 0 },
        { key: 'orange', center: 1175, delay: cycleSeconds / 4 },
      ];
      for (const swing of swings) {
        const key = swing.key;
        swing.pivot = 'translate(' + swing.center + ' ' + pivotHeight + ')';
        swing.rope = part(key + 'swing');
        swing.ruler = part(key + 'reach');
        swing.marker = part(key + 'pointer');
        swing.torso = part(key + 'torso');
        swing.shin = part(key + 'shin');
        swing.heel = part(key + 'heel');
        swing.knee = part(key + 'frontleg');
        swing.back = part(key + 'backleg');
        // Each ruler uses the same center-to-end path. Extend its
        // stroke only as the corresponding seat approaches the end.
        const [line] = swing.ruler.children;
        swing.line = line;
        swing.lineLength = line.getTotalLength();
        line.setAttribute('stroke-dasharray', swing.lineLength + ' ' + swing.lineLength);
      }
      parts.swings = swings;
      parts.cycle = cycleSeconds;
      parts.speed = angularSpeed;
      parts.limit = angleLimit;
      parts.radius = ropeLength;
      parts.end = reach;
    },
    step(n) {
      step = n;
    },
    draw(api, t, dt) {
      const elapsed = Math.max(0, t - api.stepStarted);
      api.slide.querySelector('#swing-pair-tree').setAttribute('transform', 'rotate(' + 0.7 * Math.sin(t * 0.9) + ' 180 780)');   // the wind goes on when the swings are held
      const ease = Math.min(1, elapsed * 2);
      // The orange seat reaches the positive endpoint at a quarter
      // period past the blue one. Continue to the next such endpoint
      // even when the lecturer presses the arrow midway through a swing.
      // The first cue has no stopping time. The second uses the same
      // running clock so the phase difference survives an early press.
      // The ruler remains fixed once the endpoint is reached, even if
      // the slide stays open for several further cycles.
      const period = parts.cycle;
      const quarter = period / 4;
      const start = api.stepStarted;
      const endCycle = Math.ceil((start - quarter) / period);
      const stopTime = endCycle * period + quarter;
      const displayTime = step === 1 ? t : Math.min(t, stopTime);
      const finished = step === 2 && t >= stopTime;
      const degrees = 180 / Math.PI;

      for (const swing of parts.swings) {
        // The phase offset affects the whole motion, including the
        // child's posture. The rope itself rotates as a single rigid
        // assembly, preserving both its length and the seat attachment.
        const phase = (displayTime - swing.delay) * parts.speed;
        const position = Math.cos(phase);
        const angle = parts.limit * position;
        const rotation = -angle * degrees;
        const offset = parts.radius * Math.sin(angle);
        swing.rope.setAttribute('transform', swing.pivot + ' rotate(' + rotation + ')');

        // A small lean at the hip counterbalances the child's legs.
        // Rotate the thighs around the hip and the lower legs around
        // their knees, using the same phase for both feet.
        const extension = (position + 1) / 2;
        const shoulder = 5 - 12 * extension;
        const thigh = 7 - 15 * extension;
        const bend = 20 - 51 * extension;
        const posture = 'rotate(' + shoulder + ' -12 -20)';
        swing.torso.setAttribute('transform', posture);
        swing.knee.setAttribute('transform', 'rotate(' + thigh + ' -19 -11)');
        swing.back.setAttribute('transform', 'rotate(' + thigh + ' -19 -11)');
        swing.shin.setAttribute('transform', 'rotate(' + bend + ' 38 3)');
        swing.heel.setAttribute('transform', 'rotate(' + bend + ' 30 -4)');

        // Project the seat onto the horizontal ruler, rather than
        // using the angle itself as a distance. Both pointers stop
        // with their seats when the comparison is held.
        const markerX = swing.center + offset;
        swing.marker.setAttribute('transform', 'translate(' + markerX + ' 0)');
        const visible = step === 2;
        const span = finished ? 1 : Math.min(1, elapsed / 0.45);
        swing.ruler.setAttribute('opacity', visible ? span : 0);
        const remaining = swing.lineLength * (1 - span);
        swing.line.setAttribute('stroke-dashoffset', remaining);
      }
    },
    dispose() {
      parts = null;
    },
  };
})());


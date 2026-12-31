Scene.register('why-fan', (() => {
  let parts, step;
  const part = name => parts[name];
  const transform = (name, value) => part(name).setAttribute('transform', value);
  const show = (name, value) => part(name).setAttribute('opacity', value);
  return {
    setup(api) {
      parts = {};
      for (const node of api.slide.querySelectorAll('[id^="why-fan-"]')) {
        parts[node.id.slice(8)] = node;
      }
      // Register the two readings against the same stationary center.
      // The rotor has a separate transform, so neither vector is carried
      // around by the blades. The scale is forty pixels per mil.
      const center = { x: 1370, y: 548 };
      const pixelsPerMil = 40;
      const readings = [
        { name: 'before', cue: 1, angle: 135, size: 5.6 },
        { name: 'after', cue: 2, angle: 238, size: 3.3 },
      ];
      for (const reading of readings) {
        const vector = part(reading.name + 'vector');
        const [shaft, tip] = vector.children;
        reading.shaft = shaft;
        reading.tip = tip;
        reading.length = pixelsPerMil * reading.size;
        reading.origin = 'translate(' + center.x + ' ' + center.y + ') rotate(' + reading.angle + ')';
      }
      parts.readings = readings;
      parts.center = center;
      const [curve, point] = part('guide').children;
      parts.arc = curve;
      parts.arrowhead = point;
      parts.radius = 238;
      parts.start = readings[0].angle;
      parts.finish = readings[1].angle;
      // Each plate is outside the rim. Keep the upper line stationary
      // and bring the magnitude into view when the tip reaches its mark.
      for (const reading of readings) {
        const plate = part(reading.name + 'plate');
        reading.caption = plate.children[1];
        reading.value = plate.children[2];
        reading.frame = plate.children[0];
      }
    },
    step(n) {
      step = n;
    },
    draw(api, t, dt) {
      const elapsed = Math.max(0, t - api.stepStarted);
      const ease = Math.min(1, elapsed * 2);
      // One revolution takes twelve screen seconds. The rotor turns
      // continuously through all cues, including while the guide sweeps.
      const angle = 360 * (t % 12) / 12;
      transform('rotor', 'translate(1370 548) rotate(' + angle + ')');
      const readings = parts.readings;
      for (const reading of readings) {
        const visible = step >= reading.cue;
        show(reading.name, visible ? 1 : 0);
        if (!visible) continue;

        // A direct jump to a later cue uses the completed earlier
        // measurement. On its own cue the tip moves uniformly for 1 s.
        const fraction = step > reading.cue ? 1 : Math.min(1, elapsed);
        const distance = reading.length * fraction;
        const vectorName = reading.name + 'vector';
        transform(vectorName, reading.origin);
        const headLength = Math.min(distance, 28);
        const halfWidth = headLength * 19 / 28;
        const base = headLength - distance;
        const tip = -distance;
        const outline = [
          'M', -halfWidth, base,
          'L', 0, tip,
          'L', halfWidth, base,
          'Z',
        ].join(' ');
        reading.tip.setAttribute('d', outline);
        reading.shaft.setAttribute('d', 'M0 0V' + Math.min(0, base - 4));
        reading.shaft.setAttribute('opacity', distance > 24 ? 1 : 0);
        reading.tip.setAttribute('opacity', Math.min(1, distance / 12));

        const captionOpacity = Math.min(1, fraction * 4);
        const valueOpacity = Math.max(0, (fraction - 0.8) * 5);
        reading.frame.setAttribute('opacity', captionOpacity);
        reading.caption.setAttribute('opacity', captionOpacity);
        reading.value.setAttribute('opacity', valueOpacity);
      }

      // Sweep clockwise from the first radial direction to the second.
      // The start and end are evaluated on the same fixed guide circle.
      const active = step >= 3;
      show('guide', active ? ease : 0);
      if (!active) return;
      const progress = Math.min(1, elapsed / 1.5);
      const degrees = parts.start + (parts.finish - parts.start) * progress;
      const radians = degrees * Math.PI / 180;
      const startRadians = parts.start * Math.PI / 180;
      const radius = parts.radius;
      const center = parts.center;
      const startX = center.x + radius * Math.sin(startRadians);
      const startY = center.y - radius * Math.cos(startRadians);
      const x = center.x + radius * Math.sin(radians);
      const y = center.y - radius * Math.cos(radians);
      const arc = [
        'M', startX, startY,
        'A', radius, radius, 0, 0, 1, x, y,
      ].join(' ');
      parts.arc.setAttribute('d', arc);
      // The arrowhead is tangent to the circle at every point of the
      // sweep. It stops at the second vector, leaving both tips clear.
      parts.arrowhead.setAttribute('d', 'M-18 -11L0 0L-18 11');
      const rotation = 'translate(' + x + ' ' + y + ') rotate(' + degrees + ')';
      parts.arrowhead.setAttribute('transform', rotation);
      parts.arrowhead.setAttribute('opacity', Math.min(1, progress * 8));
    },
    dispose() {
      parts = null;
    },
  };
})());


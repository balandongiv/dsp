Scene.register('why-square', (() => {
  const harmonics = [1, 3, 5];
  const sine = (n, phase) => Math.sin(2 * Math.PI * n * phase) / n;
  const height = (index, phase) => {
    let value = 0;
    for (let i = 0; i <= index; i++) {
      value += sine(harmonics[i], phase);
    }
    return 613 - 128 * 4 / Math.PI * value;
  };
  const trace = (count, point) => {
    const points = [];
    for (let i = 0; i <= count; i++) {
      const [x, y] = point(i / count);
      points.push(x.toFixed(2) + ' ' + y.toFixed(2));
    }
    return 'M' + points.join('L');
  };
  let parts;
  let step = 1;
  return {
    setup(api) {
      const part = id => api.slide.querySelector('#why-square-' + id);
      const path = id => part(id).querySelector('path');
      parts = {
        wall: part('reveal'),
        cursor: part('cursor'),
        target: part('target'),
        difference: path('difference'),
        front: part('front'),
        units: harmonics.map((n, i) => {
          const sum = path('sum' + i);
          sum.setAttribute('d', trace(720, u => [130 + 1250 * u, height(i, u)]));
          const distances = [0];
          for (let segment = 1; segment <= 720; segment++) {
            const previous = height(i, (segment - 1) / 720);
            const next = height(i, segment / 720);
            const distance = Math.hypot(1250 / 720, next - previous);
            distances.push(distances[segment - 1] + distance);
          }
          const length = sum.getTotalLength();
          const scale = length / distances[720];
          sum.setAttribute('stroke-dasharray', length + ' ' + length);
          const screen = path('osc' + i);
          screen.setAttribute('d', trace(180, u => [25 + 104 * u, 2 - 28 * Math.sin(2 * Math.PI * n * u)]));
          return {
            distances: distances.map(distance => distance * scale),
            length,
            sum,
            probe: part('probe' + i),
            unit: part('unit' + i),
            tip: part('tip' + i),
            dial: part('dial' + i),
            flow: path('flow' + i)
          };
        })
      };
    },
    step(n) {
      step = n;
    },
    draw(api, t) {
      const elapsed = Math.max(0, t - api.stepStarted);
      const travel = elapsed / 3;
      const phase = travel % 1;
      const active = step === 1 ? 0 : step === 2 && travel < 1 ? 1 : 2;
      // The common cursor is linear in phase. The sum and each generator
      // use the same phase so that a local maximum can be checked at a glance.
      const x = 130 + 1250 * phase;
      const y = height(active, phase);
      const reveal = step === 1 ? Math.min(1, travel) : 1;
      parts.wall.setAttribute('width', 30 + 1280 * reveal);
      parts.cursor.setAttribute('transform', 'translate(' + x + ' 0)');
      parts.cursor.setAttribute('opacity', Math.min(1, phase * 30, (1 - phase) * 30));
      parts.front.setAttribute('transform', 'translate(0 ' + y + ')');
      const targetY = phase < 0.5 ? 485 : 741;
      parts.target.setAttribute('transform', 'translate(0 ' + targetY + ')');
      // The orange segment measures only the part extending past the wall.
      const outside = phase < 0.5 ? y < targetY : y > targetY;
      parts.difference.setAttribute('d', outside ? 'M0 ' + targetY + 'V' + y : 'M0 ' + y);
      parts.difference.setAttribute('opacity', step === 3 ? 1 : 0);
      parts.units.forEach((unit, i) => {
        const visible = i <= active;
        // Each completed pass stays on the graph as a lighter comparison.
        // Jumping straight to the last step shows the three finished curves.
        const offset = step === 2 ? i - 1 : 0;
        const progress = step === 3 || i < active ? 1 : Math.min(1, travel - offset);
        const length = unit.length;
        const harmonic = harmonics[i];
        const sample = Math.sin(2 * Math.PI * harmonic * phase);
        const probeX = 25 + 104 * phase;
        const probeY = 2 - 28 * sample;
        unit.probe.setAttribute('transform', 'translate(' + probeX + ' ' + probeY + ')');
        unit.unit.setAttribute('opacity', visible ? 1 : 0);
        unit.sum.setAttribute('opacity', visible ? (i === active ? 1 : 0.42) : 0);
        // Arc length is nonlinear in horizontal distance. Interpolation
        // on the precomputed polyline keeps the endpoint under the cursor.
        const position = Math.max(0, progress) * 1250;
        const segment = Math.min(719, Math.floor(position * 720 / 1250));
        const fraction = position * 720 / 1250 - segment;
        const before = unit.distances[segment];
        const after = unit.distances[segment + 1];
        const drawn = before + fraction * (after - before);
        unit.sum.setAttribute('stroke-dashoffset', Math.max(0, length - drawn));
        unit.dial.setAttribute('transform', 'translate(183 6) rotate(' + 360 * harmonics[i] * phase + ')');
        unit.flow.setAttribute('stroke-dashoffset', -t * 60);
        unit.tip.setAttribute('opacity', visible && i < active ? 1 : 0);
        unit.tip.setAttribute('transform', 'translate(0 ' + height(i, phase) + ')');
      });
    },
    dispose() {
      parts = null;
    }
  };
})());
